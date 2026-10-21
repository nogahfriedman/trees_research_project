"""
hypertree_library.py — save, deduplicate, analyze and query hypertrees.

One human-readable JSON file holds every hypertree you care about, together
with precomputed invariants, so analysis is a table lookup and visualization
is one call.

Quick start
-----------
    from hypertree_library import HypertreeLibrary
    lib = HypertreeLibrary("hypertree_library.json")      # created if missing

    eid = lib.add(faces, n=10, source="tableau_anneal seed=0")   # dedupes isomorphic copies
    lib.save()

    best = lib.best(n=10)                    # entry dict with the highest avg path length
    df   = lib.to_dataframe()                # one row per hypertree (pandas)
    lib.print_table()

    from links_visualization import visualize_links
    visualize_links(best, filename="n10_links.png")   # accepts an entry directly

What is stored per entry
------------------------
    id, n, d, faces, source, label, created, tags
    summary:
      avg_path, max_path, min_path, max_possible, path_hist     (filling sizes)
      torsion             |H_{d-1}(X; Z)|  (Kalai: |det| of reduced boundary)
      ridge_degree_hist   how many (d-1)-faces lie in k d-faces of X
      vertex_degrees      number of d-faces at each vertex
      face_usage_hist     for each face of X: in how many fillings it appears
                          (= how many non-faces can be swapped in for it)
      links (d=2 only)    per vertex: edges, components, cycles, paths, ...
      link_types          multiset of link shapes, e.g. {"C5": 6}
    invariant_key         cheap isomorphism-invariant fingerprint

Everything in `summary` is recomputable from `faces` (`lib.recompute()`).
"""

from __future__ import annotations

import json
import math
import datetime as _dt
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

try:
    import networkx as nx
except ImportError:  # isomorphism dedupe and link analysis need networkx
    nx = None


# ─────────────────────────────────────────────────────────────────────────────
# Core linear algebra
# ─────────────────────────────────────────────────────────────────────────────

def _norm_faces(faces):
    return sorted(tuple(sorted(int(v) for v in f)) for f in faces)


def _boundary_matrix(cols, n, d):
    ridges = list(combinations(range(n), d))
    ridx = {r: i for i, r in enumerate(ridges)}
    M = np.zeros((len(ridges), len(cols)))
    for j, f in enumerate(cols):
        for i in range(d + 1):
            M[ridx[f[:i] + f[i + 1:]], j] += (-1) ** i
    return M, ridges


def fillings(faces, n, d=2):
    """
    Tableau T (|X| x #non-faces): column j = coefficients of the unique filling
    of ∂(non-face j) by faces of X.  Returns (T, nonfaces).
    """
    faces = _norm_faces(faces)
    fset = set(faces)
    nonfaces = [f for f in combinations(range(n), d + 1) if f not in fset]
    B, _ = _boundary_matrix(faces, n, d)
    G, _ = _boundary_matrix(nonfaces, n, d)
    T, *_ = np.linalg.lstsq(B, G, rcond=None)
    return T, nonfaces


def is_hypertree(faces, n, d=2):
    faces = _norm_faces(faces)
    if len(faces) != math.comb(n - 1, d) or len(set(faces)) != len(faces):
        return False
    B, _ = _boundary_matrix(faces, n, d)
    return np.linalg.matrix_rank(B) == len(faces)


def torsion(faces, n, d=2):
    """|H_{d-1}(X;Z)| = |det| of the boundary restricted to (d-1)-faces avoiding vertex 0."""
    faces = _norm_faces(faces)
    B, ridges = _boundary_matrix(faces, n, d)
    keep = [i for i, r in enumerate(ridges) if r[0] != 0]
    return int(round(abs(np.linalg.det(B[keep]))))


# ─────────────────────────────────────────────────────────────────────────────
# Links (d = 2): the link of v is a graph on V \ {v};  edge {u,w} <=> {v,u,w} ∈ X.
# Degree of u in lk(v) = number of triangles of X containing the edge {v,u}.
# ─────────────────────────────────────────────────────────────────────────────

def link_graph(faces, n, v):
    G = nx.Graph()
    G.add_nodes_from(u for u in range(n) if u != v)
    for f in faces:
        if v in f:
            u, w = [x for x in f if x != v]
            G.add_edge(u, w)
    return G


def describe_graph_shape(G):
    """
    Short name for a link: e.g. 'C5', 'P3', 'C4+P2', 'B3', 'B2L1' ...
    Components with no edges (isolated vertices) are counted separately.
      Cn   = cycle on n vertices          Pn = path on n vertices
      Bk   = other connected component with k independent cycles (b1 = k)
      ...Lj  the component also has j leaves (link vertices of degree 1,
             i.e. edges {v,u} lying in only one triangle)
    """
    parts = []
    isolated = 0
    for comp in nx.connected_components(G):
        H = G.subgraph(comp)
        nv, ne = H.number_of_nodes(), H.number_of_edges()
        if ne == 0:
            isolated += 1
            continue
        degs = [dd for _, dd in H.degree()]
        if ne == nv and max(degs) == 2:
            parts.append(f"C{nv}")
        elif ne == nv - 1 and max(degs) <= 2:
            parts.append(f"P{nv}")
        else:
            leaves = sum(1 for dd in degs if dd == 1)
            parts.append(f"B{ne - nv + 1}" + (f"L{leaves}" if leaves else ""))
    parts.sort()
    name = "+".join(parts) if parts else "empty"
    return name, isolated


def link_summary(faces, n):
    out = []
    for v in range(n):
        G = link_graph(faces, n, v)
        H = G.subgraph([u for u in G if G.degree(u) > 0])
        comps = nx.number_connected_components(H) if H.number_of_nodes() else 0
        shape, isolated = describe_graph_shape(G)
        out.append(dict(
            vertex=v,
            edges=G.number_of_edges(),                         # = degree of v in X
            components=comps,
            isolated=isolated,                                 # u with edge vu in no triangle
            cycle_rank=H.number_of_edges() - H.number_of_nodes() + comps,   # dim H1(link)
            max_degree=max((dd for _, dd in G.degree()), default=0),
            shape=shape,
        ))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Invariants
# ─────────────────────────────────────────────────────────────────────────────

def summarize(faces, n, d=2):
    faces = _norm_faces(faces)
    T, nonfaces = fillings(faces, n, d)
    support = np.abs(T) > 1e-8
    lengths = support.sum(axis=0)
    usage = support.sum(axis=1)

    ridge_deg = Counter()
    for f in faces:
        for i in range(d + 1):
            ridge_deg[f[:i] + f[i + 1:]] += 1
    ridge_hist = Counter(ridge_deg.get(r, 0) for r in combinations(range(n), d))
    vdeg = [sum(v in f for f in faces) for v in range(n)]

    s = dict(
        avg_path=float(lengths.mean()),
        max_path=int(lengths.max()),
        min_path=int(lengths.min()),
        max_possible=math.comb(n - 1, d),
        path_hist={int(k): int(c) for k, c in sorted(Counter(lengths.tolist()).items())},
        torsion=torsion(faces, n, d),
        ridge_degree_hist={int(k): int(c) for k, c in sorted(ridge_hist.items())},
        vertex_degrees=vdeg,
        face_usage_hist={int(k): int(c) for k, c in sorted(Counter(usage.tolist()).items())},
        hamiltonian_fraction=float((lengths == math.comb(n - 1, d)).mean()),
    )
    if d == 2 and nx is not None:
        links = link_summary(faces, n)
        s["links"] = links
        s["link_types"] = dict(sorted(Counter(l["shape"] for l in links).items(),
                                      key=lambda kv: -kv[1]))
    return s


def invariant_key(summary, n, d):
    """Cheap fingerprint: equal for isomorphic complexes (not conversely)."""
    return json.dumps([n, d, summary["torsion"], summary["path_hist"],
                       summary["ridge_degree_hist"], sorted(summary["vertex_degrees"]),
                       summary.get("link_types")], sort_keys=True)


def isomorphic(faces_a, faces_b, n):
    """Exact isomorphism test via the vertex–face incidence graph."""
    if nx is None:
        return _norm_faces(faces_a) == _norm_faces(faces_b)

    def inc(faces):
        G = nx.Graph()
        G.add_nodes_from((("v", v) for v in range(n)), kind="v")
        for f in faces:
            G.add_node(("f",) + tuple(f), kind="f")
            for v in f:
                G.add_edge(("v", v), ("f",) + tuple(f))
        return G

    return nx.is_isomorphic(inc(faces_a), inc(faces_b),
                            node_match=lambda a, b: a["kind"] == b["kind"])


def canonical_relabel(faces, n):
    """
    A readable relabeling (not a true canonical form): vertices sorted by
    (degree desc, link shape), so that equal-looking vertices sit together.
    Handy for comparing pictures of two runs.
    """
    vdeg = [sum(v in f for f in faces) for v in range(n)]
    order = sorted(range(n), key=lambda v: -vdeg[v])
    new = {v: i for i, v in enumerate(order)}
    return _norm_faces([[new[v] for v in f] for f in faces])


# ─────────────────────────────────────────────────────────────────────────────
# The library
# ─────────────────────────────────────────────────────────────────────────────

class HypertreeLibrary:
    def __init__(self, path="hypertree_library.json"):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            for e in self.data["entries"]:          # JSON turns int keys into strings
                s = e["summary"]
                for h in ("path_hist", "ridge_degree_hist", "face_usage_hist"):
                    s[h] = {int(k): v for k, v in s[h].items()}
        else:
            self.data = {"version": 1, "entries": []}

    # -- persistence ---------------------------------------------------------
    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)          # atomic: never leaves a half-written file

    # -- adding --------------------------------------------------------------
    def add(self, faces, n, d=2, source="", label="", tags=(), dedupe=True,
            check=True, verbose=True):
        """
        Add a hypertree. Returns its id. If an isomorphic copy is already
        stored, returns that id instead (and appends `source` to its sources).
        """
        faces = _norm_faces(faces)
        if check and not is_hypertree(faces, n, d):
            raise ValueError("not a hypertree (wrong size or rank deficient)")
        s = summarize(faces, n, d)
        key = invariant_key(s, n, d)
        if dedupe:
            for e in self.data["entries"]:
                if e["n"] == n and e["d"] == d and e["invariant_key"] == key \
                        and isomorphic(e["faces"], faces, n):
                    if source and source not in e["sources"]:
                        e["sources"].append(source)
                    if verbose:
                        print(f"  isomorphic to existing {e['id']} — not added")
                    return e["id"]
        k = sum(1 for e in self.data["entries"] if e["n"] == n and e["d"] == d) + 1
        eid = f"d{d}_n{n}_{k:03d}"
        entry = dict(id=eid, n=n, d=d, label=label, tags=list(tags),
                     sources=[source] if source else [],
                     created=_dt.date.today().isoformat(),
                     faces=[list(f) for f in faces],
                     summary=s, invariant_key=key)
        self.data["entries"].append(entry)
        if verbose:
            print(f"  added {eid}: avg path {s['avg_path']:.4f}/{s['max_possible']}, "
                  f"torsion {s['torsion']}")
        return eid

    def recompute(self):
        """Recompute all summaries (e.g. after adding new invariants to the code)."""
        for e in self.data["entries"]:
            e["summary"] = summarize(e["faces"], e["n"], e["d"])
            e["invariant_key"] = invariant_key(e["summary"], e["n"], e["d"])

    # -- querying ------------------------------------------------------------
    @property
    def entries(self):
        return self.data["entries"]

    def get(self, eid):
        return next(e for e in self.entries if e["id"] == eid)

    def filter(self, n=None, d=None, tag=None, **min_summary):
        """e.g. lib.filter(n=10, tag='anneal', avg_path=30) -> avg_path >= 30"""
        out = []
        for e in self.entries:
            if n is not None and e["n"] != n: continue
            if d is not None and e["d"] != d: continue
            if tag is not None and tag not in e["tags"]: continue
            if any(e["summary"].get(k, -math.inf) < v for k, v in min_summary.items()):
                continue
            out.append(e)
        return out

    def best(self, n, d=2, key="avg_path"):
        cands = self.filter(n=n, d=d)
        return max(cands, key=lambda e: e["summary"][key]) if cands else None

    def to_dataframe(self):
        import pandas as pd
        rows = []
        for e in self.entries:
            s = e["summary"]
            rows.append(dict(
                id=e["id"], n=e["n"], d=e["d"], label=e["label"],
                tags=",".join(e["tags"]),
                avg_path=s["avg_path"], max_possible=s["max_possible"],
                avg_ratio=s["avg_path"] / s["max_possible"],
                max_path=s["max_path"], hamiltonian_fraction=s["hamiltonian_fraction"],
                torsion=s["torsion"],
                ridge_degrees=s["ridge_degree_hist"],
                link_types=s.get("link_types"),
                sources="; ".join(e["sources"]),
            ))
        return pd.DataFrame(rows)

    def print_table(self):
        print(f"{'id':<14}{'label':<26}{'avg/max':>14}{'ratio':>8}{'torsion':>9}  ridge degrees")
        for e in sorted(self.entries, key=lambda e: (e["d"], e["n"], -e["summary"]["avg_path"])):
            s = e["summary"]
            print(f"{e['id']:<14}{e['label'][:25]:<26}"
                  f"{s['avg_path']:>8.3f}/{s['max_possible']:<5}"
                  f"{s['avg_path']/s['max_possible']:>8.3f}{s['torsion']:>9}  {s['ridge_degree_hist']}")

    # -- importing -----------------------------------------------------------
    def import_results_manager(self, ns, source="results_manager"):
        """Pull the saved best bases from your existing results_manager module."""
        from results_manager import get_best_result
        for n in ns:
            rec = get_best_result(n)
            if rec and "best_basis_faces" in rec:
                self.add(rec["best_basis_faces"], n, source=source,
                         label=f"results_manager best n={n}", tags=["record"])
