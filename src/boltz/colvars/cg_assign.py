"""Identical copies are interchangeable: assign them to the CG targets by distance instead of by label.

The CG likelihood ties copy G to pocket G. For chemically identical molecules that tie is arbitrary, and when the denoiser puts two copies in
each other's pockets (HIV CA hexamer, seed 0: two LEN molecules 33 A from their targets at the very first guidance call) the guidance drags
each across the protein and the run explodes. Here, at every call, the copies of a group are assigned to the target slots that minimise the
total bead distance (Hungarian assignment, per sample); a swap becomes a relabelling. At the end of the run the copies are relabelled, i.e. the
coordinate blocks (and per-token arrays) of the copies are permuted to follow the assignment, so the output is in the labelling of the input.

Copies are found from the CONTENT of the Boltz input, not from how it is written: chains with the same type and sequence (polymers) or the same
CCD code / canonical SMILES (ligands) belong together, whether they were declared as one entity with several ids or as separate entities.
Only ligand copies are grouped by default (protein chains are held by the CG-aligned start; their identity matters to the CG model; pass
``types`` to include more). Fixed (halo) chains are never grouped. Copies must have the same bead layout and the same atoms.

Nothing here is imported by stock Boltz.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment

from boltz.model.loss.diffusionv2 import weighted_rigid_align

if TYPE_CHECKING:  # cg_potential imports this module
    from boltz.colvars.cg_potential import CGMap


# ----------------------------------------------------------------------------- identity from the Boltz input
def entity_key(kind: str, spec: dict) -> Tuple:
    """Hashable identity of one input entity: ``(kind, sequence)`` for polymers, ``("ccd", CODE)`` / ``("smiles", canonical)`` for ligands."""
    if kind in ("protein", "dna", "rna"):
        return (kind, str(spec["sequence"]).strip().upper())
    if kind == "ligand":
        if "ccd" in spec:
            return ("ccd", str(spec["ccd"]).strip().upper())
        from rdkit import Chem

        mol = Chem.MolFromSmiles(str(spec["smiles"]))
        if mol is None:
            raise ValueError(f"cannot parse the ligand SMILES {spec['smiles']!r}")
        return ("smiles", Chem.MolToSmiles(mol))
    raise ValueError(f"unknown entity type {kind!r}")


def chain_identity(inputs: Union[str, Path, dict]) -> Dict[str, Tuple]:
    """``{chain name: identity key}`` for every chain of a Boltz input (a dict, or the path of its YAML)."""
    if not isinstance(inputs, dict):
        with open(inputs) as f:
            inputs = yaml.safe_load(f)
    out: Dict[str, Tuple] = {}
    for ent in inputs["sequences"]:
        (kind, spec), = ent.items()
        ids = spec["id"]
        key = entity_key(kind, spec)
        for c in ids if isinstance(ids, (list, tuple)) else [ids]:
            out[str(c)] = key
    return out


@dataclass
class CopyGroup:
    chains: List[str]  # chain names, one per copy
    beads: np.ndarray  # (n_copies, beads_per_copy) bead indices into the CG map, same bead order in every copy


def find_copy_groups(
    inputs: Union[str, Path, dict],
    cg_map: "CGMap",
    types: Sequence[str] = ("ligand",),
    fixed_chains: Sequence[str] = (),
) -> List[CopyGroup]:
    """Groups of identical copies that are interchangeable: same identity in the input, not fixed, same bead layout (else skipped with a warning).
    ``types`` selects which entity types may be grouped (``"ligand"``, ``"protein"``, ``"rna"``, ``"dna"``)."""
    ident = chain_identity(inputs)
    fixed = set(map(str, fixed_chains))
    by_key: Dict[Tuple, List[str]] = {}
    for c, key in ident.items():
        kind = "ligand" if key[0] in ("ccd", "smiles") else key[0]
        if kind in types and c not in fixed:
            by_key.setdefault(key, []).append(c)
    beads_of: Dict[str, List[int]] = {}
    for k, b in enumerate(cg_map.beads):
        beads_of.setdefault(str(b.atoms[0][0]), []).append(k)

    def layout(c):
        return tuple(tuple(sorted((pos, name) for _, pos, name in cg_map.beads[k].atoms)) for k in beads_of.get(c, ()))

    groups = []
    for key, chains in by_key.items():
        chains = [c for c in chains if c in beads_of]  # a copy with no bead has nothing to assign
        if len(chains) < 2:
            continue
        if len({layout(c) for c in chains}) != 1:
            warnings.warn(f"identical copies {chains} have different CG bead layouts: not interchangeable, left as labelled", stacklevel=2)
            continue
        groups.append(CopyGroup(chains=chains, beads=np.array([beads_of[c] for c in chains])))
    return groups


# ----------------------------------------------------------------------------- the assignment
def best_permutations(pred: torch.Tensor, target_aligned: torch.Tensor, groups: Sequence[CopyGroup], bead_ix: Sequence[torch.Tensor],
                      current: Optional[List[np.ndarray]] = None) -> List[np.ndarray]:
    """For every group, ``(n_samples, n_copies)`` int array: copy i is assigned to target slot ``perm[b, i]`` (the one minimising the total squared
    distance between the copy's beads and the slot's aligned target beads, Hungarian). pred / target_aligned: (n_samples, n_beads, 3)."""
    out = []
    for g, ix in zip(groups, bead_ix):
        ix = ix.to(pred.device)
        P = pred[:, ix]  # (b, copies, beads, 3)
        A = target_aligned[:, ix]
        cost = ((P[:, :, None] - A[:, None]) ** 2).sum((-1, -2)).cpu().numpy()  # (b, copy i, slot j)
        perms = np.zeros((cost.shape[0], cost.shape[1]), dtype=int)
        for b in range(cost.shape[0]):
            row, col = linear_sum_assignment(cost[b])
            perms[b, row] = col
        out.append(perms)
    return out


def permute_target(target: torch.Tensor, bead_ix: Sequence[torch.Tensor], perms: Sequence[np.ndarray]) -> torch.Tensor:
    """``(n_samples, n_beads, 3)`` target in which copy i carries the target beads of slot ``perms[g][b, i]`` (``target``: (n_beads, 3))."""
    n_samples = perms[0].shape[0] if perms else 1
    t = target.unsqueeze(0).expand(n_samples, -1, -1).clone()
    for ix, p in zip(bead_ix, perms):
        ix = ix.to(target.device)
        for b in range(p.shape[0]):
            t[b, ix] = target[ix[torch.as_tensor(p[b], device=target.device)]]
    return t


# ----------------------------------------------------------------------------- relabelling the output
def copy_blocks(feats: dict, chain_ids: Dict[str, int], groups: Sequence[CopyGroup]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Per group ``(atom_idx, token_idx)``, each ``(n_copies, size)``: the atoms and tokens of every copy, in their own order, so that block i of
    one copy corresponds element by element to block i of the others. Raises if the copies are not the same size or have different atom names."""
    a2t = feats["atom_to_token"][0]
    tok_of_atom = a2t.argmax(-1)
    asym_tok = feats["asym_id"][0]
    asym_atom = asym_tok[tok_of_atom]
    pad = feats["atom_pad_mask"][0].bool()
    chars = feats["ref_atom_name_chars"][0].argmax(-1)  # (n_atoms, 4)
    out = []
    for g in groups:
        atoms, toks = [], []
        for c in g.chains:
            a = ((asym_atom == chain_ids[c]) & pad).nonzero().squeeze(-1)
            t = (asym_tok == chain_ids[c]).nonzero().squeeze(-1)
            atoms.append(a)
            toks.append(t)
        if len({len(a) for a in atoms}) != 1 or len({len(t) for t in toks}) != 1:
            raise ValueError(f"copies {g.chains} do not have the same number of atoms / tokens")
        A = torch.stack(atoms)
        if not all(torch.equal(chars[A[0]], chars[A[i]]) for i in range(1, len(atoms))):
            raise ValueError(f"copies {g.chains} do not have the same atom names")
        out.append((A, torch.stack(toks)))
    return out


def relabel(coords: torch.Tensor, token_repr: Optional[torch.Tensor], blocks: Sequence[Tuple[torch.Tensor, torch.Tensor]],
            perms: Sequence[np.ndarray]):
    """Permute the copies of every group so that copy i's coordinates (and token representation) move to slot ``perms[g][b, i]``: afterwards slot j
    holds the molecule that was assigned to target j. ``coords`` (n_samples, n_atoms, 3), ``token_repr`` (n_samples, n_tokens, d) or None."""
    out = coords.clone()
    rep = None if token_repr is None else token_repr.clone()
    for (A, T), p in zip(blocks, perms):
        A, T = A.to(coords.device), T.to(coords.device)
        for b in range(p.shape[0]):
            src = torch.as_tensor(p[b], device=coords.device)
            out[b, A[src]] = coords[b, A]
            if rep is not None:
                rep[b, T[src]] = token_repr[b, T]
    return out, rep


def assign_target(pred: torch.Tensor, target: torch.Tensor, align: torch.Tensor, groups: Sequence[CopyGroup], bead_ix: Sequence[torch.Tensor]):
    """What ``CGPotential`` needs at every call: the per-sample target with the identical copies assigned to the slots nearest to them, the
    rigid alignment of that target onto ``pred``, and the permutations. ``pred`` (b, n_beads, 3) bead centres, ``target`` (n_beads, 3),
    ``align`` (n_beads,) bool mask of the beads used for the fit. Returns ``(aligned_target (b, n_beads, 3), perms)``."""
    b = pred.shape[0]
    mask = align.float().unsqueeze(0).expand(b, -1)
    ones = torch.ones_like(mask)
    t = target.unsqueeze(0).expand(b, -1, -1)
    aligned0 = weighted_rigid_align(t, pred, ones, mask)  # with the labelled assignment: only used to find the nearest slots
    perms = best_permutations(pred, aligned0, groups, bead_ix)
    if not perms:
        return aligned0, perms
    return weighted_rigid_align(permute_target(target, bead_ix, perms), pred, ones, mask), perms


def make_final_hook(cg_pot, chain_ids: Dict[str, int]):
    """Hook for ``AtomDiffusion.final_hook``: relabel the identical copies of the finished sample(s) so that every copy sits in the slot (target
    pocket) it was assigned to, coordinates and per-token representation together. ``hook.last`` keeps ``[(chains, perms (n_samples, n_copies))]``."""
    cache = {}

    def hook(coords, token_repr, feats):
        if not cg_pot.copy_groups:
            return coords, token_repr
        key = id(feats["atom_to_token"])
        if key not in cache:
            cache.clear()
            cache[key] = copy_blocks(feats, chain_ids, cg_pot.copy_groups)
        perms = cg_pot.final_permutations(coords)
        hook.last = [(g.chains, p) for g, p in zip(cg_pot.copy_groups, perms)]
        return relabel(coords, token_repr, cache[key], perms)

    hook.last = []
    return hook
