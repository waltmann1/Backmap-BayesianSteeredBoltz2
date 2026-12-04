"""VDW overlap term that also acts WITHIN a chain, for the late-VDW clean-up of CG sampling.

Boltz's ``VDWOverlapPotential`` keeps only pairs of atoms of different, unconnected chains: its connectivity matrix starts as the identity, so
atoms of one chain never see each other. Backmapping needs them to: neighbouring nucleotides that overlap, a ring against the next residue, a
loop folded onto itself, the atoms of one ligand. (Measured, heavy-atom pairs closer than 2 A and more than 3 bonds apart: four RNA runs with the stock late VDW had 9-62, four CA pentamer runs 4-7; with the same-chain term both were 0, with the bead fit unchanged within the run-to-run noise; DNA, which had none, gave identical output.)

:class:`CGVDWOverlapPotential` is the stock term with one change: pairs inside a chain are kept unless the two atoms are at most
three bonds apart (MD-style 1-2 / 1-3 / 1-4 exclusions, see :mod:`boltz.colvars.cg_topology`). Pairs between chains are exactly the stock
ones. Bonds inside a ligand come from the ``token_bonds`` of the features; polymer residues from the CCD molecules in ``mol_dir``.

:func:`late_vdw_potentials` builds it with the stock parameters and the late window used by ``CGSampler``. Stock Boltz is not changed.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from boltz.colvars import cg_init
from boltz.colvars.cg_potential import _decode_atom_names
from boltz.colvars.cg_topology import exclusions
from boltz.data import const
from boltz.model.potentials.potentials import VDWOverlapPotential


class CGVDWOverlapPotential(VDWOverlapPotential):
    """Stock VDWOverlap plus the pairs inside a chain that are more than ``depth`` bonds apart. ``mol_dir`` holds the CCD pickles
    (``<boltz cache>/mols``)."""

    def __init__(self, parameters=None, mol_dir=None, depth: int = 3):
        super().__init__(parameters)
        if mol_dir is None:
            raise ValueError("CGVDWOverlapPotential needs mol_dir (the CCD molecule directory, <boltz cache>/mols)")
        self.mol_dir = mol_dir
        self.depth = int(depth)
        self._cached = None  # (the atom_to_token tensor the keys were built for, sorted keys of the excluded pairs)
        self.reported = False

    def _excluded_keys(self, feats, chain, res, pad, n):
        """Sorted int64 ``i * n + j`` of the bonded pairs (<= depth bonds), indices in the padded atom order. Built once per input."""
        a2t = feats["atom_to_token"]
        if self._cached is not None and self._cached[0] is a2t:
            return self._cached[1]
        real = pad.nonzero().squeeze(-1).cpu()
        tok = a2t[0].argmax(-1).cpu()
        rtype = feats["res_type"][0].argmax(-1).cpu()
        names = _decode_atom_names(feats["ref_atom_name_chars"][0].cpu())
        nonpoly = (feats["mol_type"][0].long() == const.chain_type_ids["NONPOLYMER"]).cpu()
        pos = {int(a): k for k, a in enumerate(real.tolist())}
        # a ligand token is one atom: ligand bonds are bonds between tokens
        first_atom = {int(t): int(a) for a, t in enumerate(a2t[0].argmax(-1).cpu())}
        extra = []
        for a, b in feats["token_bonds"][0, :, :, 0].nonzero().cpu().tolist():
            if nonpoly[a] and nonpoly[b] and a in first_atom and b in first_atom:
                ia, ib = first_atom[a], first_atom[b]
                if ia in pos and ib in pos:
                    extra.append((pos[ia], pos[ib]))
        ex = exclusions(
            [int(chain[i]) for i in real],
            [int(res[i]) for i in real],
            [const.tokens[int(rtype[tok[i]])] for i in real],
            [names[i] for i in real],
            self.mol_dir,
            depth=self.depth,
            lig=[bool(nonpoly[tok[i]]) for i in real],
            extra_bonds=extra,
        )
        idx = real.tolist()
        keys = torch.tensor(sorted(idx[a] * n + idx[b] for a, b in ex), dtype=torch.long)
        self._cached = (a2t, keys)
        return keys

    def compute_args(self, feats, parameters):
        a2t = feats["atom_to_token"].float()
        chain = torch.bmm(a2t, feats["asym_id"].unsqueeze(-1).float()).squeeze(-1).long()[0]
        res = torch.bmm(a2t, feats["residue_index"].unsqueeze(-1).float()).squeeze(-1).long()[0]
        pad = feats["atom_pad_mask"][0].bool()
        n = chain.shape[0]
        device = chain.device
        single_ion = (torch.bincount(chain[pad]) > 1)[chain]
        radii = torch.zeros(const.num_elements, dtype=torch.float32, device=device)
        radii[1:119] = torch.tensor(const.vdw_radii, dtype=torch.float32, device=device)
        atom_radii = (feats["ref_element"].float() @ radii.unsqueeze(-1)).squeeze(-1)[0]
        pair = torch.triu_indices(n, n, 1, device=device)
        i, j = pair[0], pair[1]
        connected = torch.eye(int(chain.max()) + 1, device=device, dtype=torch.bool)
        ci = feats["connected_chain_index"][0]
        connected[ci[0], ci[1]] = True
        connected[ci[1], ci[0]] = True
        same = chain[i] == chain[j]
        # stock keeps pairs of unconnected chains only; here pairs inside a chain are kept too ...
        keep = pad[i] & pad[j] & single_ion[i] & single_ion[j] & (~connected[chain[i], chain[j]] | same)
        # ... unless the two atoms are bonded or within `depth` bonds of each other
        bonded = torch.isin(i * n + j, self._excluded_keys(feats, chain, res, pad, n).to(device))
        keep &= ~(same & bonded)
        pair = pair[:, keep]
        lower = atom_radii[pair].sum(dim=0) * (1.0 - parameters["buffer"])
        if not self.reported:
            self.reported = True
            s = chain[pair[0]] == chain[pair[1]]
            print(
                f"[cg_vdw] {pair.shape[1]} pairs ({int(s.sum())} within a chain, {int((~s).sum())} between chains); "
                f"{int(self._cached[1].numel())} bonded pairs excluded"
            )
        return pair, (torch.ones_like(lower), lower, None), None, None, None


def late_vdw_potentials(vdw_late_steps: Optional[int], n_steps: int, vdw_weight: float, mol_dir) -> List[CGVDWOverlapPotential]:
    """The VDW term of ``CGSampler``: the stock VDWOverlap parameters (buffer, resampling weight) with the guidance weight ``vdw_weight`` only
    in the last ``vdw_late_steps`` guided steps of a run of ``n_steps`` steps. ``[]`` when ``vdw_late_steps`` is None."""
    if vdw_late_steps is None:
        return []
    from boltz.model.potentials.potentials import get_potentials
    from boltz.model.potentials.schedules import PiecewiseStepFunction

    stock = get_potentials(
        {"fk_steering": True, "physical_guidance_update": True, "contact_guidance_update": False, "colvars_guidance_update": False},
        boltz2=True,
    )
    out = []
    thr = cg_init.late_steps_threshold(vdw_late_steps, n_steps)
    for p in stock:
        if isinstance(p, VDWOverlapPotential):
            params = dict(p.parameters)
            params["guidance_weight"] = PiecewiseStepFunction(thresholds=[thr], values=[float(vdw_weight), 0.0])
            out.append(CGVDWOverlapPotential(parameters=params, mol_dir=mol_dir))
    return out
