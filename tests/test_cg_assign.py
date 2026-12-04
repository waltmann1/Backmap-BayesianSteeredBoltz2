"""CPU tests of the identical-copy assignment (``cg_assign``): grouping by content, Hungarian assignment, target permutation, relabelling."""

import numpy as np
import pytest
import torch

from boltz.colvars.cg_assign import (
    CopyGroup,
    best_permutations,
    chain_identity,
    copy_blocks,
    find_copy_groups,
    permute_target,
    relabel,
)
from boltz.colvars.cg_potential import CGBead, CGMap
from boltz.data.feature.featurizerv2 import convert_atom_name


# ----------------------------------------------------------------------------- identity
def _inputs(*entities):
    return {"version": 1, "sequences": [{k: v} for k, v in entities]}


def test_identity_ignores_how_copies_are_declared():
    # same ligand as separate entities, with two spellings of one SMILES, and a different molecule
    inp = _inputs(("ligand", {"id": "G", "smiles": "CC(=O)O"}), ("ligand", {"id": "H", "smiles": "OC(=O)C"}),
                  ("ligand", {"id": "I", "smiles": "CCO"}), ("ligand", {"id": ["J", "K"], "ccd": "IHP"}), ("ligand", {"id": "L", "ccd": "ihp"}),
                  ("protein", {"id": ["A", "B"], "sequence": "mkv"}), ("protein", {"id": "C", "sequence": "MKV"}))
    ident = chain_identity(inp)
    assert ident["G"] == ident["H"] != ident["I"]
    assert ident["J"] == ident["K"] == ident["L"]
    assert ident["A"] == ident["B"] == ident["C"]
    assert ident["G"] != ident["J"] and ident["A"] != ident["G"]


def _cmap(chains, layout_for=None):
    beads = []
    for c in chains:
        for j, names in enumerate((layout_for or {}).get(c, [["C1", "C2"], ["C3"]])):
            beads.append(CGBead(atoms=[(c, 0, n) for n in names], name=f"{c}{j}"))
    return CGMap(beads)


def test_find_copy_groups_defaults_and_exclusions():
    inp = _inputs(("ligand", {"id": "G", "smiles": "CC(=O)O"}), ("ligand", {"id": "H", "smiles": "OC(=O)C"}), ("ligand", {"id": "I", "smiles": "CCO"}),
                  ("protein", {"id": ["A", "B"], "sequence": "MKV"}))
    cmap = _cmap("GHIAB")
    g = find_copy_groups(inp, cmap)
    assert len(g) == 1 and g[0].chains == ["G", "H"], "only ligand copies are grouped by default; the singleton I is not a group"
    assert g[0].beads.shape == (2, 2)
    assert {tuple(x.chains) for x in find_copy_groups(inp, cmap, types=("ligand", "protein"))} == {("G", "H"), ("A", "B")}
    assert find_copy_groups(inp, cmap, fixed_chains=["H"]) == [], "a fixed copy leaves the group with one member"


def test_layout_mismatch_is_skipped_with_a_warning():
    inp = _inputs(("ligand", {"id": ["G", "H"], "smiles": "CC(=O)O"}))
    cmap = _cmap("GH", {"G": [["C1", "C2"], ["C3"]], "H": [["C1"], ["C2", "C3"]]})
    with pytest.warns(UserWarning, match="different CG bead layouts"):
        assert find_copy_groups(inp, cmap) == []


def test_copy_without_beads_is_ignored():
    inp = _inputs(("ligand", {"id": ["G", "H", "I"], "smiles": "CC(=O)O"}))
    g = find_copy_groups(inp, _cmap("GH"))
    assert len(g) == 1 and g[0].chains == ["G", "H"]


# ----------------------------------------------------------------------------- assignment
def _toy(n_copies=3, m=2, seed=0):
    rng = np.random.default_rng(seed)
    target = torch.from_numpy(rng.normal(size=(n_copies * m, 3)).astype(np.float32)) * 20
    bead_ix = [torch.arange(n_copies * m).reshape(n_copies, m)]
    return target, bead_ix


def test_best_permutations_recover_a_swap_per_sample():
    target, bead_ix = _toy()
    group = [CopyGroup(chains=list("GHI"), beads=bead_ix[0].numpy())]
    pred = target.unsqueeze(0).repeat(3, 1, 1)
    pred[1, bead_ix[0][0]], pred[1, bead_ix[0][1]] = target[bead_ix[0][1]].clone(), target[bead_ix[0][0]].clone()  # sample 1: copies 0 and 1 swapped
    pred[2] = target[bead_ix[0][[2, 0, 1]].reshape(-1)]  # sample 2: a rotation of the three copies
    (perm,) = best_permutations(pred, target.unsqueeze(0).repeat(3, 1, 1), group, bead_ix)
    assert perm[0].tolist() == [0, 1, 2]
    assert perm[1].tolist() == [1, 0, 2]
    assert perm[2].tolist() == [2, 0, 1]  # copy 0 holds slot 2's beads, copy 1 slot 0's, copy 2 slot 1's
    t = permute_target(target, bead_ix, [perm])
    assert torch.allclose(t, pred, atol=1e-5), "with the permuted target every sample has zero residual"


def test_unswapped_copies_keep_the_identity_assignment():
    target, bead_ix = _toy(n_copies=4)
    group = [CopyGroup(chains=list("GHIJ"), beads=bead_ix[0].numpy())]
    noisy = target.unsqueeze(0) + 0.5 * torch.randn(1, *target.shape)
    (perm,) = best_permutations(noisy, target.unsqueeze(0), group, bead_ix)
    assert perm[0].tolist() == [0, 1, 2, 3]
    assert torch.allclose(permute_target(target, bead_ix, [perm]), target.unsqueeze(0))


def test_no_groups_is_a_no_op():
    target, _ = _toy()
    assert best_permutations(target.unsqueeze(0), target.unsqueeze(0), [], []) == []


# ----------------------------------------------------------------------------- relabelling
def _feats(chain_sizes, names_for=None):
    """Ligand-like layout: one token per atom, chains of the given sizes; atom names C1..Cn per chain unless overridden."""
    n = sum(chain_sizes)
    asym = [c for c, s in enumerate(chain_sizes) for _ in range(s)]
    chars = torch.zeros(1, n, 4, 64)
    k = 0
    for c, s in enumerate(chain_sizes):
        for j in range(s):
            nm = (names_for or {}).get((c, j), f"C{j + 1}")
            for slot, code in enumerate(convert_atom_name(nm)):
                chars[0, k, slot, code] = 1
            k += 1
    return {"atom_to_token": torch.eye(n).unsqueeze(0), "asym_id": torch.tensor([asym]), "atom_pad_mask": torch.ones(1, n), "ref_atom_name_chars": chars}


def test_relabel_moves_blocks_and_tokens_together_and_is_stable():
    feats = _feats([3, 3, 3])  # chains 0, 1, 2 of 3 atoms
    chain_ids = {"G": 0, "H": 1, "I": 2}
    g = [CopyGroup(chains=["G", "H", "I"], beads=np.arange(3)[:, None])]
    blocks = copy_blocks(feats, chain_ids, g)
    coords = torch.arange(27, dtype=torch.float32).reshape(1, 9, 3)
    rep = torch.arange(9, dtype=torch.float32).reshape(1, 9, 1)
    perm = [np.array([[1, 0, 2]])]  # copy 0 -> slot 1, copy 1 -> slot 0, copy 2 stays
    new, newrep = relabel(coords, rep, blocks, perm)
    assert torch.equal(new[0, 3:6], coords[0, 0:3]) and torch.equal(new[0, 0:3], coords[0, 3:6]) and torch.equal(new[0, 6:9], coords[0, 6:9])
    assert torch.equal(newrep[0, 3:6], rep[0, 0:3]) and torch.equal(newrep[0, 0:3], rep[0, 3:6]), "per-token arrays follow the coordinates"
    # a 3-cycle, and the identity as a no-op
    new3, _ = relabel(coords, None, blocks, [np.array([[1, 2, 0]])])
    assert torch.equal(new3[0, 3:6], coords[0, 0:3]) and torch.equal(new3[0, 6:9], coords[0, 3:6]) and torch.equal(new3[0, 0:3], coords[0, 6:9])
    same, none = relabel(coords, None, blocks, [np.array([[0, 1, 2]])])
    assert torch.equal(same, coords) and none is None
    # after relabelling, the copies sit in their assigned slots, so the assignment is the identity again
    target = coords[0].clone()
    pred = coords.clone()
    pred[0, 0:3], pred[0, 3:6] = coords[0, 3:6].clone(), coords[0, 0:3].clone()  # copies 0 and 1 physically swapped
    bead_ix = [torch.arange(9).reshape(3, 3)]
    gg = [CopyGroup(chains=["G", "H", "I"], beads=bead_ix[0].numpy())]
    (p,) = best_permutations(pred, target.unsqueeze(0), gg, bead_ix)
    assert p[0].tolist() == [1, 0, 2]
    fixed, _ = relabel(pred, None, blocks, [p])
    assert torch.equal(fixed[0], target)
    (p2,) = best_permutations(fixed, target.unsqueeze(0), gg, bead_ix)
    assert p2[0].tolist() == [0, 1, 2]


def test_relabel_only_touches_the_grouped_copies():
    feats = _feats([2, 3, 3])  # chain 0 (2 atoms) is not in the group
    chain_ids = {"G": 1, "H": 2}
    blocks = copy_blocks(feats, chain_ids, [CopyGroup(chains=["G", "H"], beads=np.arange(2)[:, None])])
    coords = torch.randn(2, 8, 3)
    new, _ = relabel(coords, None, blocks, [np.array([[1, 0], [0, 1]])])
    assert torch.equal(new[:, :2], coords[:, :2]), "atoms outside the group are untouched"
    assert torch.equal(new[0, 2:5], coords[0, 5:8]) and torch.equal(new[1], coords[1]), "sample 0 swapped, sample 1 left as it is"


def test_copy_blocks_reject_unequal_copies():
    g = [CopyGroup(chains=["G", "H"], beads=np.arange(2)[:, None])]
    with pytest.raises(ValueError, match="same number"):
        copy_blocks(_feats([3, 4]), {"G": 0, "H": 1}, g)
    with pytest.raises(ValueError, match="atom names"):
        copy_blocks(_feats([3, 3], {(1, 2): "N9"}), {"G": 0, "H": 1}, g)


# ----------------------------------------------------------------------------- inside CGPotential and the final hook
from boltz.colvars.cg_assign import make_final_hook  # noqa: E402
from boltz.colvars.cg_potential import CGPotential  # noqa: E402
from boltz.model.loss.diffusionv2 import weighted_rigid_align  # noqa: E402

NP = 200  # protein beads dominate the rigid alignment, as in a real system (1386 protein vs 42 ligand beads)


def _pot(copy_groups=None):
    """200 protein beads (chain A, one atom each) + two identical 3-bead ligand copies G, H (one atom per bead); beads = atoms."""
    beads = [CGBead(atoms=[("A", i, "CA")], name=f"c{i}") for i in range(NP)]
    beads += [CGBead(atoms=[(c, 0, n)], name=f"{c}{n}") for c in "GH" for n in ("C1", "C2", "C3")]
    cmap = CGMap(beads)
    rng = np.random.default_rng(0)
    tgt = rng.normal(size=(len(beads), 3)).astype(np.float32) * 10
    tgt[NP : NP + 3] += [40, 0, 0]  # pocket G far from pocket H
    tgt[NP + 3 : NP + 6] -= [40, 0, 0]
    n = len(beads)
    pot = CGPotential(cmap, tgt, sigma=1.0, parameters={"fk_lambda": 4.0}, copy_groups=copy_groups)
    pot._W, pot._n_atoms = torch.eye(n), n
    return pot, torch.from_numpy(tgt)


def _groups():
    return [CopyGroup(chains=["G", "H"], beads=np.arange(NP, NP + 6).reshape(2, 3))]


def test_potential_residual_is_zero_for_swapped_copies_only_with_groups():
    plain, tgt = _pot()
    grouped, _ = _pot(_groups())
    x = tgt.clone().unsqueeze(0)
    xs = x.clone()
    xs[0, NP : NP + 3], xs[0, NP + 3 : NP + 6] = x[0, NP + 3 : NP + 6].clone(), x[0, NP : NP + 3].clone()  # the two copies swapped
    assert plain.compute_variable(xs, None).norm(dim=-1).max() > 30
    assert grouped.compute_variable(xs, None).norm(dim=-1).max() < 1e-3
    assert grouped.compute_variable(x, None).norm(dim=-1).max() < 1e-4, "no swap: unchanged"
    # the protein beads are not part of the group: swapping two of them is still seen
    xp = x.clone()
    xp[0, 0], xp[0, 1] = x[0, 1].clone(), x[0, 0].clone()
    assert grouped.compute_variable(xp, None).norm(dim=-1).max() > 1.0


def test_potential_without_groups_is_the_plain_residual_and_gradient_is_finite_with_them():
    plain, tgt = _pot()
    x = (tgt + 0.3 * torch.randn_like(tgt)).unsqueeze(0).repeat(2, 1, 1)
    W, target, _, align = plain._on(x.device)
    mask = align.float().unsqueeze(0).expand(2, -1)
    pred = torch.einsum("kn,bnd->bkd", W, x)  # the same bead-centre computation as the potential (immune to a global matmul precision setting)
    ref = pred - weighted_rigid_align(target.unsqueeze(0).expand(2, -1, -1), pred, torch.ones_like(mask), mask)
    assert torch.allclose(plain.compute_variable(x, None), ref, atol=1e-5), "copy_groups=None: exactly the previous behaviour"
    grouped, _ = _pot(_groups())
    xg = x.clone().requires_grad_(True)
    grouped.bead_energy(grouped.compute_variable(xg, None)).sum().backward()
    assert torch.isfinite(xg.grad).all() and xg.grad.abs().max() > 0
    assert grouped.compute_variable(x, None).shape == (2, len(target), 3)


def test_final_hook_relabels_coordinates_and_tokens_and_records_the_assignment():
    pot, tgt = _pot(_groups())
    n = len(tgt)
    # features: chain A = 200 atoms/tokens, G and H = 3 atoms/tokens each (one token per atom), atom names C1..C3 in both copies
    sizes = [NP, 3, 3]
    feats = _feats(sizes, {(0, j): "CA" for j in range(NP)})
    chain_ids = {"A": 0, "G": 1, "H": 2}
    hook = make_final_hook(pot, chain_ids)
    x = tgt.clone().unsqueeze(0).repeat(2, 1, 1)
    x[1, NP : NP + 3], x[1, NP + 3 : NP + 6] = tgt[NP + 3 : NP + 6].clone(), tgt[NP : NP + 3].clone()  # sample 1: copies swapped
    rep = torch.arange(n, dtype=torch.float32).reshape(1, n, 1).repeat(2, 1, 1)
    out, out_rep = hook(x, rep, feats)
    assert torch.allclose(out, tgt.unsqueeze(0).repeat(2, 1, 1), atol=1e-4), "after relabelling every copy sits in the slot of its own target"
    assert torch.equal(out_rep[0], rep[0]) and torch.equal(out_rep[1, NP : NP + 3], rep[1, NP + 3 : NP + 6]), "tokens follow the coordinates"
    (chains, perms), = hook.last
    assert chains == ["G", "H"] and perms.tolist() == [[0, 1], [1, 0]]
    # relabelling is stable: a second pass finds nothing to move
    again, _ = hook(out, out_rep, feats)
    assert torch.allclose(again, out) and hook.last[0][1].tolist() == [[0, 1], [0, 1]]


def test_final_hook_is_a_no_op_without_groups():
    pot, tgt = _pot()
    hook = make_final_hook(pot, {"A": 0})
    x = tgt.clone().unsqueeze(0)
    out, rep = hook(x, None, {})
    assert out is x and rep is None
