"""CG-aligned start for the reverse diffusion, and the step bookkeeping that goes with it.

Stock Boltz starts from pure noise (sigma = sigma_max * sigma_data = 2560 A) and fixes the arrangement of the chains
while the CG guidance is still off (it switches on below 125 A). Chains of identical sequence then end up in an
arbitrary assignment, and the guidance has to drag them to their beads, which can blow the run up. Here the reverse
process starts at a lower noise level ``start_noise`` from

    x_init = x_ref + sigma(start_noise) * eps,        eps ~ N(0, I),

where ``x_ref`` places every atom from the CG model: an atom in a bead sits at the bead's target; an atom in no bead is
placed by linear interpolation, along the chain's residue index, between the nearest beads of its chain (clamped at the
ends); fixed ("halo") atoms sit at their known coordinates. Only the steps with sigma <= start_noise are run.

What we found (HIV CA pentamer + IP6, M-protein dimer; see the README):
  * start_noise = 125 A (the level where guidance switches on) keeps the chain assignment, and gives the atoms that no
    bead guides enough noise levels to settle: with the original map (40 % of the residues without a bead) the
    unmapped residues end 3-4 A from the truth, against 9-10 A at 40 A. It costs about 119 of 200 steps.
  * 60 A is enough when every residue is in a bead (about 101 steps), 40 A and 20 A are not safe everywhere.

Nothing here is imported by stock Boltz.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import torch

#: Default start noise level (Angstrom) and the smallest value that is safe when some residues have no bead.
DEFAULT_START_NOISE = 125.0
UNMAPPED_MIN_START_NOISE = 100.0


def first_step_at_or_below(sigmas, start_noise: float) -> int:
    """Index of the first entry of the (decreasing, 0-terminated) schedule with sigma <= start_noise."""
    sigmas = torch.as_tensor(sigmas)
    return int((sigmas <= start_noise).nonzero()[0])


def steps_remaining(sigmas, num_sampling_steps: int, start_noise: Optional[float]) -> int:
    """Number of diffusion steps that run: all of them, or those after the cut at ``start_noise``."""
    if start_noise is None:
        return int(num_sampling_steps)
    return int(num_sampling_steps) - first_step_at_or_below(sigmas, start_noise)


def late_steps_threshold(n_last: int, n_steps: int) -> float:
    """``steering_t`` threshold such that a schedule 'on while steering_t <= threshold' acts in the last ``n_last``
    GUIDED steps of a run of ``n_steps`` steps (``steering_t = 1 - step / n_steps``; the final step is never guided,
    so the last guided step is ``n_steps - 2``)."""
    if n_last < 1:
        raise ValueError("the number of late steps must be >= 1")
    return (int(n_last) + 1) / float(n_steps) + 1e-9


def unmapped_fraction(W, asym, res, pad) -> float:
    """Fraction of the residues (of all chains) that have no atom in any bead.
    W (n_beads, n_atoms) weights; asym/res/pad per-atom numpy arrays."""
    W = np.asarray(W)
    in_bead = (W > 0).any(axis=0)
    pad = np.asarray(pad, bool)
    keys = {(int(a), int(r)) for a, r in zip(np.asarray(asym)[pad], np.asarray(res)[pad])}
    mapped = {(int(a), int(r)) for a, r, m in zip(np.asarray(asym)[pad], np.asarray(res)[pad], in_bead[pad]) if m}
    return 1.0 - len(mapped) / max(len(keys), 1)


def check_start_noise(start_noise: Optional[float], frac_unmapped: float) -> None:
    """Warn when residues without a bead start from too little noise to settle (see the module docstring)."""
    if start_noise is not None and frac_unmapped > 0 and start_noise < UNMAPPED_MIN_START_NOISE:
        warnings.warn(
            f"start_noise={start_noise:g} A with {100 * frac_unmapped:.0f}% of the residues outside any bead: "
            f"the unguided residues start from too little noise to find their positions (the original-map "
            f"pentamer ended 9-10 A off at 40 A). Use start_noise >= {UNMAPPED_MIN_START_NOISE:g} "
            f"(default {DEFAULT_START_NOISE:g}), or map every residue.",
            stacklevel=3,
        )


def build_x_ref(W, target, asym, res, pad, fixed_idx=None, fixed_known=None) -> np.ndarray:
    """x_ref (n_atoms, 3) float32.

    W (n_beads, n_atoms) row-normalised weights, target (n_beads, 3); asym/res/pad: per-atom numpy arrays (chain id,
    residue index, real-atom mask). Atoms of a bead -> that bead's target. Other atoms -> interpolation along the
    residue index between the beads of the same chain. ``fixed_idx``/``fixed_known``: atoms held at known coordinates
    (in the frame of the targets) are set to them afterwards.
    """
    W = np.asarray(W)
    target = np.asarray(target, float)
    n_beads, n_atoms = W.shape
    x = np.zeros((n_atoms, 3))
    has = np.zeros(n_atoms, bool)
    owner = np.where((W > 0).any(0), W.argmax(0), -1)
    for i in np.nonzero(owner >= 0)[0]:
        x[i] = target[owner[i]]
        has[i] = True
    # bead position along its chain: mean residue index of its atoms; chain of a bead = chain of its atoms
    pos = np.full(n_beads, np.nan)
    chain = np.full(n_beads, -1)
    for k in range(n_beads):
        mb = np.nonzero(W[k] > 0)[0]
        if mb.size:
            pos[k] = res[mb].mean()
            chain[k] = asym[mb[0]]
    fixed_mask = np.zeros(n_atoms, bool)
    if fixed_idx is not None:
        fixed_mask[np.asarray(fixed_idx, dtype=int)] = True
    for c in sorted({int(a) for a in asym[pad]}):
        ks = [k for k in range(n_beads) if chain[k] == c]
        free = np.nonzero((asym == c) & pad & ~has & ~fixed_mask)[0]
        if not len(free):
            continue
        if not ks:
            raise ValueError(
                f"chain with asym id {c} has atoms outside any bead and no bead (and no fixed coordinates) to place them from"
            )
        ks = sorted(ks, key=lambda k: pos[k])
        p = pos[ks]
        T = target[ks]
        for i in free:
            r = float(res[i])
            j = int(np.searchsorted(p, r))
            if j <= 0:
                x[i] = T[0]
            elif j >= len(p):
                x[i] = T[-1]
            else:
                f = (r - p[j - 1]) / max(p[j] - p[j - 1], 1e-9)
                x[i] = (1 - f) * T[j - 1] + f * T[j]
    if fixed_idx is not None:
        x[np.asarray(fixed_idx, dtype=int)] = np.asarray(fixed_known, float)
    return x.astype(np.float32)


def make_init_coords_hook(cg_pot, fixed=None, chain_ids=None, start_noise=None):
    """Hook for ``AtomDiffusion.init_coords_hook``: x_ref from the CG potential's map and targets (and the fixed atoms'
    known coordinates), as a ``(1, n_atoms, 3)`` tensor. On first use it warns if ``start_noise`` is too low for
    the residues that have no bead (:func:`check_start_noise`)."""
    cache = {}

    def hook(shape, feats):
        key = (id(feats), tuple(shape))
        if key not in cache:
            cg_pot.compute_args(feats)  # resolves the weights
            tok = feats["atom_to_token"][0].argmax(-1)
            asym = feats["asym_id"][0][tok].cpu().numpy()
            res = feats["residue_index"][0][tok].cpu().numpy()
            pad = feats["atom_pad_mask"][0].bool().cpu().numpy()
            fidx = fknown = None
            if fixed is not None:
                idx, known = fixed._resolve(feats, chain_ids)
                fidx, fknown = idx.cpu().numpy(), known.cpu().numpy()
            W = cg_pot._W.numpy()
            cache.clear()
            cache[key] = torch.from_numpy(
                build_x_ref(W, cg_pot._target.numpy(), asym, res, pad, fidx, fknown)
            ).unsqueeze(0)
            hook.unmapped = unmapped_fraction(W, asym, res, pad)
            check_start_noise(start_noise, hook.unmapped)
        return cache[key]

    hook.unmapped = None
    return hook
