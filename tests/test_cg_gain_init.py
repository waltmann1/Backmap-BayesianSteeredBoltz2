"""CPU tests of the per-bead gain, the CG-aligned start bookkeeping and the late-VDW step count."""

import types

import numpy as np
import pytest
import torch

from boltz.colvars import cg_init
from boltz.colvars.cg_potential import CGBead, CGMap, CGPotential, bead_scale, resolve_cg_map
from boltz.model.modules.diffusionv2 import AtomDiffusion

from test_cg_potential import CHAINS, N_ATOMS, _target_from, cmap, make_feats, rot


def _pot(target, n_ref=None, sigma=1.0):
    return CGPotential(cmap(), target, sigma=sigma, chain_ids=CHAINS, parameters={"fk_lambda": 4.0}, bead_gain_n_ref=n_ref)


def _setup():
    torch.manual_seed(0)
    x = torch.randn(2, N_ATOMS, 3) * 5
    feats = make_feats()
    target = _target_from(x[0], rot(), np.zeros(3, np.float32))
    return x, feats, target


# ----------------------------------------------------------------------------- per-bead gain
def test_bead_scale_is_n_eff_over_n_ref():
    W = resolve_cg_map(cmap(), make_feats(), CHAINS)
    s = bead_scale(W, 5.0)
    # beads of 2, 1, 1 equal-weight atoms, and one with weights 1:3 (n_eff = 1 / (0.25**2 + 0.75**2) = 1.6)
    assert s.tolist() == pytest.approx([2 / 5, 1 / 5, 1 / 5, 1.6 / 5])
    with pytest.raises(ValueError):
        bead_scale(W, 0.0)


def test_gain_off_is_the_stock_gradient_and_energy_is_never_changed():
    x, feats, target = _setup()
    p = {"fk_lambda": 4.0}
    plain, gain = _pot(target), _pot(target, n_ref=5.0)
    # stock path: n_ref = None must not alter anything
    assert plain.bead_gain_n_ref is None
    assert torch.allclose(plain.compute(x, feats, p), gain.compute(x, feats, p))  # resampling energy untouched
    g_plain = plain.compute_gradient(x, feats, p)
    assert g_plain.abs().max() > 0 and torch.isfinite(g_plain).all()


def test_gain_gradient_is_the_scaled_per_bead_gradient():
    """grad_i = sum_k s_k W_ki r_k / (sigma^2 fk_lambda), r_k the bead residual (aligned target held fixed)."""
    x, feats, target = _setup()
    p = {"fk_lambda": 4.0}
    for sigma in (1.0, 2.0):
        for n_ref, scaled in ((None, False), (5.0, True)):
            pot = _pot(target, n_ref=n_ref, sigma=sigma)
            pot.compute_args(feats)  # resolves the weights, as the sampler does
            W = resolve_cg_map(cmap(), feats, CHAINS)
            s = bead_scale(W, 5.0) if scaled else torch.ones(W.shape[0])
            r = pot.compute_variable(x, None)  # (batch, n_beads, 3)
            expected = torch.einsum("kn,bk,bkd->bnd", W, s.expand(x.shape[0], -1), r) / (sigma**2 * p["fk_lambda"])
            assert torch.allclose(pot.compute_gradient(x, feats, p), expected, atol=1e-6)


def test_every_bead_centre_moves_alike_whatever_its_size():
    """With the gain, a bead centre responds to its residual as r / (sigma^2 n_ref) for 1-atom and 2-atom beads alike."""
    x, feats, target = _setup()
    p = {"fk_lambda": 1.0}
    pot = _pot(target, n_ref=5.0)
    pot.compute_args(feats)
    r = pot.compute_variable(x, None)
    g = pot.compute_gradient(x, feats, p)
    # beads b1 and b2 are the single atoms CA(B,0), CA(B,1); b0 averages two atoms. b3 overlaps b0/b2, so use b1 (atom 3):
    # its atom is in no other bead, so grad = s_1 * r_1 / sigma^2 = r_1 / n_ref for n_eff = 1
    assert torch.allclose(g[:, 3], r[:, 1] / 5.0, atol=1e-6)


def test_gain_constructor_validation():
    x, feats, target = _setup()
    with pytest.raises(ValueError):
        _pot(target, n_ref=0.0)
    with pytest.raises(ValueError):
        _pot(target, n_ref=-1.0)


# ----------------------------------------------------------------------------- start bookkeeping
def _schedule(n=200):
    sm = types.SimpleNamespace(rho=7, sigma_min=1e-4, sigma_max=160.0, sigma_data=16.0, num_sampling_steps=n, device="cpu")
    return AtomDiffusion.sample_schedule(sm, n)


@pytest.mark.parametrize("t0,remaining", [(40.0, 97), (125.0, 119)])
def test_steps_remaining_matches_the_runs_that_were_logged(t0, remaining):
    """The pentamer logs said: t0=40 -> 97 steps remain (start sigma 38.81), t0=125 -> 119 (start 119.99)."""
    s = _schedule()
    assert cg_init.steps_remaining(s, 200, t0) == remaining
    k = cg_init.first_step_at_or_below(s, t0)
    assert s[k] <= t0 < s[k - 1]
    assert cg_init.steps_remaining(s, 200, None) == 200


@pytest.mark.parametrize("n_steps", [97, 119, 200])
def test_late_steps_threshold_gives_exactly_n_guided_steps(n_steps):
    """'on while steering_t <= threshold' covers the last N GUIDED steps (the final step is never guided)."""
    for n_last in (1, 5, 10):
        thr = cg_init.late_steps_threshold(n_last, n_steps)
        on = [i for i in range(n_steps - 1) if (1.0 - i / n_steps) <= thr]  # guided steps are i < n_steps - 1
        assert len(on) == n_last
        assert on[-1] == n_steps - 2
    with pytest.raises(ValueError):
        cg_init.late_steps_threshold(0, 100)


def test_diffusion_cut_matches_the_experiment_patch_semantics():
    """What AtomDiffusion.sample does with start_sigma: sigmas[first:], remaining steps n - first (same as the sample_schedule patch)."""
    full = _schedule(200)
    first = int((full <= 125.0).nonzero()[0])
    cut = full[first:]
    assert len(cut) - 1 == 200 - first == cg_init.steps_remaining(full, 200, 125.0)
    assert cut[0] <= 125.0 and cut[-1] == 0


# ----------------------------------------------------------------------------- x_ref
def _toy():
    # one chain, 6 residues (index 0..5), atoms: two per residue; beads: CA of residues 1 and 4 only
    n = 12
    res = np.repeat(np.arange(6), 2)
    asym = np.zeros(n, int)
    pad = np.ones(n, bool)
    W = np.zeros((2, n))
    W[0, 2] = 1.0  # residue 1, first atom
    W[1, 8] = 1.0  # residue 4, first atom
    target = np.array([[0.0, 0, 0], [30.0, 0, 0]])
    return W, target, asym, res, pad


def test_x_ref_beads_interpolation_and_clamping():
    W, target, asym, res, pad = _toy()
    x = cg_init.build_x_ref(W, target, asym, res, pad)
    assert np.allclose(x[2], [0, 0, 0]) and np.allclose(x[8], [30, 0, 0])  # atoms in beads sit on their targets
    assert np.allclose(x[0], [0, 0, 0]) and np.allclose(x[1], [0, 0, 0])  # before the first bead: clamped
    assert np.allclose(x[3], [0, 0, 0])  # the second atom of a mapped residue sits at its residue's point
    assert np.allclose(x[4], [10, 0, 0]) and np.allclose(x[6], [20, 0, 0])  # linear in residue index (2 and 3 of 1..4)
    assert np.allclose(x[10], [30, 0, 0])  # after the last bead: clamped


def test_x_ref_fixed_atoms_use_their_known_coordinates_and_need_no_bead():
    W, target, asym, res, pad = _toy()
    known = np.array([[7.0, 7, 7], [8.0, 8, 8]])
    x = cg_init.build_x_ref(W, target, asym, res, pad, fixed_idx=[4, 5], fixed_known=known)
    assert np.allclose(x[[4, 5]], known)
    assert np.allclose(x[2], [0, 0, 0])  # the rest as before
    # a chain with no bead at all is fine when all its free atoms are fixed ...
    asym2 = np.zeros(12, int)
    asym2[6:] = 1
    W2 = np.zeros((1, 12))
    W2[0, 2] = 1.0
    x2 = cg_init.build_x_ref(W2, target[:1], asym2, res, pad, fixed_idx=list(range(6, 12)), fixed_known=np.ones((6, 3)))
    assert np.allclose(x2[6:], 1.0)
    # ... and fails loudly when it is not
    with pytest.raises(ValueError):
        cg_init.build_x_ref(W2, target[:1], asym2, res, pad)


def test_unmapped_fraction_and_the_start_noise_warning():
    W, target, asym, res, pad = _toy()
    frac = cg_init.unmapped_fraction(W, asym, res, pad)
    assert frac == pytest.approx(4 / 6)  # residues 1 and 4 have a bead
    with pytest.warns(UserWarning, match="outside any bead"):
        cg_init.check_start_noise(40.0, frac)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cg_init.check_start_noise(125.0, frac)  # enough noise: no warning
        cg_init.check_start_noise(40.0, 0.0)  # everything mapped: no warning
        cg_init.check_start_noise(None, frac)  # stock start: no warning
