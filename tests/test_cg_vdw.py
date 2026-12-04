"""CPU tests of the same-chain VDW term (``cg_topology`` exclusions, ``CGVDWOverlapPotential``, ``late_vdw_potentials``).

Synthetic CCD molecules are pickled into a temporary ``mol_dir`` so nothing needs the Boltz cache; one test uses the real IHP (IP6) entry when it
is available and is skipped otherwise.
"""

import os
import pickle
from pathlib import Path

import networkx as nx
import pytest
import torch
from rdkit import Chem

from boltz.colvars import cg_init
from boltz.colvars.cg_topology import exclusions, mol_graph
from boltz.colvars.cg_vdw import CGVDWOverlapPotential, late_vdw_potentials
from boltz.data import const
from boltz.data.feature.featurizerv2 import convert_atom_name
from boltz.model.potentials.potentials import VDWOverlapPotential
from boltz.model.potentials.schedules import PiecewiseStepFunction

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)


def _dump(mol_dir: Path, code: str, atoms, bonds):
    """Pickle a heavy-atom RDKit molecule with ``name`` properties: atoms = [(name, atomic number)], bonds = [(name, name)]."""
    m = Chem.RWMol()
    idx = {}
    for name, z in atoms:
        a = Chem.Atom(z)
        a.SetProp("name", name)
        idx[name] = m.AddAtom(a)
    for a, b in bonds:
        m.AddBond(idx[a], idx[b], Chem.BondType.SINGLE)
    with open(mol_dir / f"{code}.pkl", "wb") as f:
        pickle.dump(m.GetMol(), f)


@pytest.fixture
def mol_dir(tmp_path):
    d = tmp_path / "mols"
    d.mkdir()
    # a residue shaped like ALA (the polymer link C(i)-N(i+1) is added by the exclusion code)
    _dump(d, "ALA", [("N", 7), ("CA", 6), ("C", 6), ("O", 8), ("CB", 6)], [("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB")])
    # a decoy entry called LIG (a real CCD code that Boltz-written PDBs use for every ligand): must never be used for ligand atoms
    _dump(d, "LIG", [("N1", 7), ("N3", 7), ("C4", 6)], [("N1", "N3"), ("N3", "C4")])
    return d


def _polymer_atoms():
    """Chain 0: two ALA residues (indices 0, 1); chain 1: one ALA residue. -> (chain, res, resname, atom name) lists."""
    names = ["N", "CA", "C", "O", "CB"]
    rows = [(0, r, "ALA", n) for r in (0, 1) for n in names] + [(1, 0, "ALA", n) for n in names]
    return [list(x) for x in zip(*rows)]


def _idx(rows, chain, res, name):
    return next(k for k in range(len(rows[0])) if (rows[0][k], rows[1][k], rows[3][k]) == (chain, res, name))


def test_polymer_link_and_depth(mol_dir):
    rows = _polymer_atoms()
    ex = exclusions(*rows, mol_dir)
    has = lambda a, b: (min(a, b), max(a, b)) in ex
    i = lambda r, n: _idx(rows, 0, r, n)
    assert has(i(0, "C"), i(1, "N")), "the peptide bond"
    assert has(i(0, "CA"), i(1, "N")) and has(i(0, "O"), i(1, "N")), "1-3 across the link"
    assert has(i(0, "CA"), i(1, "CA")) and has(i(0, "CB"), i(1, "N")) and has(i(0, "O"), i(1, "CA")), "1-4 across the link"
    assert not has(i(0, "CB"), i(1, "CA")) and not has(i(0, "O"), i(1, "CB")), "1-5 is kept"
    assert has(i(0, "N"), i(0, "C")) and has(i(0, "CB"), i(0, "O")), "1-3 / 1-4 inside a residue"
    assert not has(i(0, "N"), _idx(rows, 1, 0, "N")), "nothing is excluded between chains"


def test_no_link_when_residue_indices_are_not_consecutive(mol_dir):
    rows = _polymer_atoms()
    rows[1] = [r * 5 if c == 0 else r for c, r in zip(rows[0], rows[1])]  # chain 0 residues 0 and 5
    ex = exclusions(*rows, mol_dir)
    assert (min(_idx(rows, 0, 0, "C"), _idx(rows, 0, 5, "N")), max(_idx(rows, 0, 0, "C"), _idx(rows, 0, 5, "N"))) not in ex


def test_unknown_or_modified_residue_excludes_inside_and_both_neighbours(mol_dir):
    rows = _polymer_atoms()
    rows[2] = ["XXX" if (c, r) == (0, 1) else n for c, r, n in zip(rows[0], rows[1], rows[2])]  # residue 1 of chain 0: no CCD entry
    ex = exclusions(*rows, mol_dir)
    inside = [k for k in range(len(rows[0])) if (rows[0][k], rows[1][k]) == (0, 1)]
    res0 = [k for k in range(len(rows[0])) if (rows[0][k], rows[1][k]) == (0, 0)]
    assert all((min(a, b), max(a, b)) in ex for a in inside for b in inside if a != b)
    assert all((min(a, b), max(a, b)) in ex for a in inside for b in res0), "against the previous residue (the link atoms are unknown)"
    # atom names that are not all in the graph (a modified residue typed as its parent) are treated the same way
    rows = _polymer_atoms()
    rows[3] = ["ZZ" if (c, r, n) == (0, 1, "CB") else n for c, r, n in zip(rows[0], rows[1], rows[3])]
    ex = exclusions(*rows, mol_dir)
    inside = [k for k in range(len(rows[0])) if (rows[0][k], rows[1][k]) == (0, 1)]
    assert all((min(a, b), max(a, b)) in ex for a in inside for b in inside if a != b)


def test_ligand_atoms_never_use_the_ccd_and_take_bonds_from_extra_bonds(mol_dir):
    # a linear 8-atom ligand called LIG (a real CCD code: the decoy entry in mol_dir must be ignored); bonds come from extra_bonds
    n = 8
    names = [f"X{k}" for k in range(n)]
    chain = [(k, k + 1) for k in range(n - 1)]
    ex = exclusions([0] * n, [0] * n, ["LIG"] * n, names, mol_dir, lig=[True] * n, extra_bonds=chain)
    want = {(i, j) for i in range(n) for j in range(i + 1, n) if j - i <= 3}
    assert ex == want and len(want) == 18
    # without the flag the residue is "unknown" (no usable graph) and every pair inside it is excluded: more than the bonded ones
    assert len(exclusions([0] * n, [0] * n, ["LIG"] * n, names, mol_dir)) == 28
    # a ligand whose atom names ARE those of the decoy entry still takes its bonds from extra_bonds only
    d = exclusions([0, 0, 0], [0, 0, 0], ["LIG"] * 3, ["N1", "N3", "C4"], mol_dir, lig=[True] * 3, extra_bonds=[])
    assert d == set(), "no bonds given -> nothing excluded, the decoy's N1-N3-C4 bonds are not used"


def test_mol_graph_unknown_codes(mol_dir):
    assert mol_graph("UNK", mol_dir) is None and mol_graph("XXX", mol_dir) is None
    g = mol_graph("ALA", mol_dir)
    assert g["CA"] == frozenset({"N", "C", "CB"})


# ----------------------------------------------------------------------------- the potential on Boltz-shaped features
def _feats(atoms, polymer=True, bonds=()):
    """atoms = [(asym, residue index, residue code, atom name, atomic number)]. Polymer: one token per residue; ligand: one token per atom."""
    n = len(atoms)
    if polymer:
        keys = sorted({(a[0], a[1]) for a in atoms})
        tok = [keys.index((a[0], a[1])) for a in atoms]
        code = {k: next(a[2] for a in atoms if (a[0], a[1]) == k) for k in keys}
        res_type = [const.token_ids[code[k]] for k in keys]
        mol_type = [const.chain_type_ids["PROTEIN"]] * len(keys)
        asym = [k[0] for k in keys]
        resid = [k[1] for k in keys]
    else:
        tok = list(range(n))
        res_type = [const.token_ids["UNK"]] * n
        mol_type = [const.chain_type_ids["NONPOLYMER"]] * n
        asym = [a[0] for a in atoms]
        resid = [a[1] for a in atoms]
    nt = len(res_type)
    a2t = torch.zeros(1, n, nt)
    for k, t in enumerate(tok):
        a2t[0, k, t] = 1
    chars = torch.zeros(1, n, 4, 64)
    for k, a in enumerate(atoms):
        for s, c in enumerate(convert_atom_name(a[3])):
            chars[0, k, s, c] = 1
    tb = torch.zeros(1, nt, nt, 1)
    for i, j in bonds:
        tb[0, i, j, 0] = tb[0, j, i, 0] = 1
    return {
        "atom_to_token": a2t, "asym_id": torch.tensor([asym]), "residue_index": torch.tensor([resid]), "atom_pad_mask": torch.ones(1, n),
        "ref_atom_name_chars": chars, "ref_element": torch.nn.functional.one_hot(torch.tensor([[a[4] for a in atoms]]), 128).float(),
        "res_type": torch.nn.functional.one_hot(torch.tensor([res_type]), 33).float(), "mol_type": torch.tensor([mol_type]),
        "token_bonds": tb, "connected_chain_index": torch.zeros(1, 2, 0, dtype=torch.long),
    }


PARAMS = {"guidance_interval": 1, "guidance_weight": 1.0, "resampling_weight": 1.0, "buffer": 0.225}
ELEM = {"N": 7, "CA": 6, "C": 6, "O": 8, "CB": 6}


def _pairs(pot, feats):
    return {tuple(p) for p in pot.compute_args(feats, {"buffer": 0.225})[0].T.tolist()}


def test_potential_keeps_far_same_chain_pairs_and_leaves_inter_chain_pairs_alone(mol_dir):
    atoms = [(c, r, "ALA", n, ELEM[n]) for c, r in ((0, 0), (0, 1), (1, 0)) for n in ("N", "CA", "C", "O", "CB")]
    feats = _feats(atoms)
    stock = _pairs(VDWOverlapPotential(parameters=dict(PARAMS)), feats)
    assert stock and all(atoms[i][0] != atoms[j][0] for i, j in stock), "stock: pairs between chains only"
    new = _pairs(CGVDWOverlapPotential(parameters=dict(PARAMS), mol_dir=mol_dir), feats)
    assert {p for p in new if atoms[p[0]][0] != atoms[p[1]][0]} == stock, "pairs between chains are exactly the stock ones"
    key = lambda c, r, n: next(k for k, a in enumerate(atoms) if a[:2] == (c, r) and a[3] == n)
    has = lambda a, b: (min(a, b), max(a, b)) in new
    assert not has(key(0, 0, "C"), key(0, 1, "N")) and not has(key(0, 0, "CA"), key(0, 1, "CA")), "bonded / 1-4 pairs are excluded"
    assert has(key(0, 0, "CB"), key(0, 1, "CA")) and has(key(0, 0, "O"), key(0, 1, "CB")), "1-5 pairs across the link are kept"
    assert has(key(0, 0, "N"), key(0, 0, "CB")) is False, "N-CB inside a residue is 1-3 (N-CA-CB)"
    same = [p for p in new if atoms[p[0]][0] == atoms[p[1]][0]]
    assert same and len(new) > len(stock)


def test_potential_ligand_bonds_come_from_token_bonds(mol_dir):
    n = 6  # a 6-ring ligand + a second copy as another chain
    atoms = [(c, 0, "LIG", f"X{k}", 6) for c in (0, 1) for k in range(n)]
    bonds = [(c * n + k, c * n + (k + 1) % n) for c in (0, 1) for k in range(n)]
    feats = _feats(atoms, polymer=False, bonds=bonds)
    new = _pairs(CGVDWOverlapPotential(parameters=dict(PARAMS), mol_dir=mol_dir), feats)
    g = nx.cycle_graph(n)
    far = {(c * n + i, c * n + j) for c in (0, 1) for i in range(n) for j in range(i + 1, n) if nx.shortest_path_length(g, i, j) > 3}
    same = {p for p in new if atoms[p[0]][0] == atoms[p[1]][0]}
    assert same == far == set(), "in a 6-ring every pair is within 3 bonds: nothing is kept inside the ligand"
    # a chain of 8 atoms: pairs > 3 bonds apart are kept, and only those
    m = 8
    atoms = [(0, 0, "LIG", f"X{k}", 6) for k in range(m)] + [(1, 0, "LIG", f"Y{k}", 6) for k in range(m)]
    bonds = [(k, k + 1) for k in range(m - 1)] + [(m + k, m + k + 1) for k in range(m - 1)]
    new = _pairs(CGVDWOverlapPotential(parameters=dict(PARAMS), mol_dir=mol_dir), _feats(atoms, polymer=False, bonds=bonds))
    same = {p for p in new if atoms[p[0]][0] == atoms[p[1]][0]}
    want = {(c * m + i, c * m + j) for c in (0, 1) for i in range(m) for j in range(i + 1, m) if j - i > 3}
    assert same == want
    assert len({p for p in new if atoms[p[0]][0] != atoms[p[1]][0]}) == m * m


def test_potential_needs_a_mol_dir():
    with pytest.raises(ValueError):
        CGVDWOverlapPotential(parameters=dict(PARAMS))


def test_late_vdw_potentials_window_and_stock_parameters(mol_dir):
    assert late_vdw_potentials(None, 119, 1.0, mol_dir) == []
    pots = late_vdw_potentials(10, 119, 2.0, mol_dir)
    assert len(pots) == 1 and isinstance(pots[0], CGVDWOverlapPotential)
    gw = pots[0].parameters["guidance_weight"]
    assert isinstance(gw, PiecewiseStepFunction)
    assert pots[0].parameters["buffer"] == 0.225 and "resampling_weight" in pots[0].parameters  # the stock values
    # the window is the last 10 guided steps whatever the run length (same count as cg_init.late_steps_threshold)
    for n_steps in (97, 119, 200):
        thr = cg_init.late_steps_threshold(10, n_steps)
        on = [i for i in range(n_steps - 1) if (1.0 - i / n_steps) <= thr]
        assert len(on) == 10


@pytest.mark.skipif(not (Path(os.environ.get("BOLTZ_CACHE", "/nonexistent")) / "mols" / "IHP.pkl").exists(), reason="needs the Boltz CCD cache (IHP)")
def test_real_ip6_two_copies_nothing_bonded_is_kept():
    mol_dir = Path(os.environ["BOLTZ_CACHE"]) / "mols"
    mol = pickle.load(open(mol_dir / "IHP.pkl", "rb"))
    names = [a.GetProp("name") for a in mol.GetAtoms()]
    elem = [a.GetAtomicNum() for a in mol.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    m = len(names)
    atoms = [(c, 0, "LIG", names[k], elem[k]) for c in (0, 1) for k in range(m)]
    b2 = [(c * m + i, c * m + j) for c in (0, 1) for i, j in bonds]
    new = _pairs(CGVDWOverlapPotential(parameters=dict(PARAMS), mol_dir=mol_dir), _feats(atoms, polymer=False, bonds=b2))
    dist = dict(nx.all_pairs_shortest_path_length(nx.Graph(bonds)))
    want = {(c * m + i, c * m + j) for c in (0, 1) for i in range(m) for j in range(i + 1, m) if dist[i][j] > 3}
    assert {p for p in new if atoms[p[0]][0] == atoms[p[1]][0]} == want
