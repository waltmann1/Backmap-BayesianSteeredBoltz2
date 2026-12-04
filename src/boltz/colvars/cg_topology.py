"""Covalent topology for non-bonded exclusions, as in MD: no VDW between atoms that are 1-2, 1-3 or 1-4 bonded.

Boltz's own VDWOverlap term masks every pair of atoms of one chain (its connectivity matrix starts as the identity), so it never
sees overlaps within a chain (neighbouring nucleotides, a ring against the next residue, atoms of one ligand). To use it within a chain
the bonded pairs must be excluded, which needs the bond graph:

  * residue atoms of a polymer: the bond graph of the CCD molecule Boltz itself uses (``<mol_dir>/<code>.pkl``, heavy atoms), joined to the
    next residue of the chain by the polymer link (nucleic acids O3'(i)-P(i+1), proteins C(i)-N(i+1)) when the residue indices are
    consecutive;
  * residue code unknown, or atom names that are not all in the graph (modified residues): every pair inside that residue and between it and
    the two neighbouring residues of its chain is excluded;
  * non-polymer atoms (ligands, ions): the code means nothing (Boltz types every ligand atom UNK, and a PDB it writes calls the ligand
    LIG, which is itself a CCD entry), so no CCD lookup; their bonds are given explicitly (the ``token_bonds`` of the features).

Pure Python / torch-free except for the lookup of the CCD pickles (RDKit). Nothing here is imported by stock Boltz.
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

#: residue codes of nucleic-acid tokens (the polymer link is O3'-P instead of C-N), and the codes that carry no usable graph
NUCLEIC = frozenset({"A", "C", "G", "U", "N", "DA", "DC", "DG", "DT", "DU", "DN"})
UNKNOWN_POLYMER = frozenset({"UNK", "N", "DN", "<pad>", "-"})


@lru_cache(maxsize=None)
def _graph(mol_dir: str, code: str) -> Optional[Dict[str, frozenset]]:
    path = Path(mol_dir) / f"{code}.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        mol = pickle.load(f)
    names = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 1:
            names[a.GetIdx()] = a.GetProp("name") if a.HasProp("name") else a.GetPDBResidueInfo().GetName().strip()
    g = {n: set() for n in names.values()}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in names and j in names:
            g[names[i]].add(names[j])
            g[names[j]].add(names[i])
    return {k: frozenset(v) for k, v in g.items()}


def mol_graph(code: str, mol_dir) -> Optional[Dict[str, frozenset]]:
    """``{atom name: bonded atom names}`` (heavy atoms) of a CCD code, or ``None`` if the code is unknown or has no graph."""
    if code in UNKNOWN_POLYMER:
        return None
    return _graph(str(mol_dir), code)


def exclusions(
    chain: Sequence[int],
    res: Sequence[int],
    resname: Sequence[str],
    atomname: Sequence[str],
    mol_dir,
    depth: int = 3,
    lig: Optional[Sequence[bool]] = None,
    extra_bonds: Optional[Iterable[Tuple[int, int]]] = None,
) -> Set[Tuple[int, int]]:
    """Set of ``(i, j)``, ``i < j``: atom pairs at most ``depth`` bonds apart.

    The arguments are per-atom sequences of equal length: chain id, residue index, residue code, atom name. ``lig`` (optional) marks the atoms
    of non-polymer molecules (``True``); those are never looked up in the CCD and get their bonds from ``extra_bonds`` (pairs of indices
    into these sequences). A polymer residue whose code has no graph, or whose atoms are not all in the graph, excludes all pairs inside it.
    """
    n = len(atomname)
    by_res: Dict[Tuple[int, int], Dict[str, int]] = {}
    for i in range(n):
        by_res.setdefault((chain[i], res[i]), {})[atomname[i]] = i
    adj = [set() for _ in range(n)]
    excl: Set[Tuple[int, int]] = set()
    for (c, r), atoms in by_res.items():
        first = next(iter(atoms.values()))
        if lig is not None and any(lig[i] for i in atoms.values()):
            continue  # ligand: bonds come from extra_bonds
        code = resname[first]
        g = mol_graph(code, mol_dir)
        if g is None or any(a not in g for a in atoms):
            # unknown / modified residue: its bonds are not known, so exclude everything inside it and against both neighbours in the
            # chain (the polymer link atoms cannot be told apart); a missed exclusion would count a bond as an overlap
            idx = sorted(atoms.values())
            excl.update((a, b) for k, a in enumerate(idx) for b in idx[k + 1:])
            for dr in (-1, 1):
                nb = by_res.get((c, r + dr))
                if nb:
                    excl.update((min(a, b), max(a, b)) for a in idx for b in nb.values())
            continue
        for a, i in atoms.items():
            for b in g[a]:
                if b in atoms:
                    adj[i].add(atoms[b])
        nxt = by_res.get((c, r + 1))
        if nxt is not None:
            link = ("O3'", "P") if code in NUCLEIC else ("C", "N")
            if link[0] in atoms and link[1] in nxt:
                adj[atoms[link[0]]].add(nxt[link[1]])
                adj[nxt[link[1]]].add(atoms[link[0]])
    for a, b in extra_bonds or ():
        adj[a].add(b)
        adj[b].add(a)
    for s in range(n):
        seen, frontier = {s}, {s}
        for _ in range(depth):
            frontier = {k for f in frontier for k in adj[f]} - seen
            seen |= frontier
        excl.update((s, t) if s < t else (t, s) for t in seen if t != s)
    return excl
