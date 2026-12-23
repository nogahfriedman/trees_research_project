"""Exhaustive search over all hypertrees on n vertices with at most one free edge (n = 6, 7 or 8).

usage: python run_exhaustive.py [n]        (default 8; needs g++; under a minute)

Compiles exhaustive_n8.cpp, runs it for every possible link of a vertex that lies in exactly n-1 triangles,
prints labelled counts and best averages, and for n = 8 writes the isomorphism classes above 19.286
to n8_top_classes.csv. The argument is explained in notes/n8-solved-2026-12-23.md.
"""
import csv, math, os, subprocess, sys, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, permutations
import numpy as np
from verify import check

HERE = os.path.dirname(os.path.abspath(__file__))


def links(n):
    """Graphs on 1..n-1 with n-1 edges, no isolated vertex and at most one leaf:
    {isomorphism type: [representative, number of labelled copies]}.
    A type lists, per component, (size, length of the tail)."""
    V, out = range(1, n), {}
    for g in combinations(combinations(V, 2), n - 1):
        d = Counter(x for e in g for x in e)
        if len(d) < n - 1 or sum(v == 1 for v in d.values()) > 1:
            continue
        adj = defaultdict(set)
        for a, b in g:
            adj[a].add(b); adj[b].add(a)
        seen, sig = set(), []
        for s in V:
            if s in seen:
                continue
            stack, comp = [s], set()
            while stack:
                x = stack.pop()
                if x not in comp:
                    comp.add(x); stack += adj[x] - comp
            seen |= comp
            leaf, tail = [x for x in comp if d[x] == 1], 0
            if leaf:
                x, prev = leaf[0], None
                while d[x] != 3:
                    prev, x = x, next(y for y in adj[x] if y != prev)
                    tail += 1
            sig.append((len(comp), tail))
        out.setdefault(tuple(sorted(sig)), [g, 0])[1] += 1
    return out


def canonical(X, n=8):
    """Smallest relabelling of a face list, and the order of its automorphism group."""
    tid = np.zeros((n, n, n), int)
    for i, f in enumerate(combinations(range(n), 3)):
        for q in permutations(f):
            tid[q] = i
    P, X = np.array(list(permutations(range(n)))), np.array(X)
    im = np.sort(tid[P[:, X[:, 0]], P[:, X[:, 1]], P[:, X[:, 2]]], axis=1)
    first = im[np.lexsort(im.T[::-1])[0]]
    return tuple(first), int((im == first).all(1).sum())


def main(n):
    cut = 60 if n == 8 else 0              # print complexes with at most this many zeros
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "ex")
        subprocess.run(["g++", "-O3", "-march=native", "-o", exe, os.path.join(HERE, "exhaustive_n8.cpp")], check=True)
        L = links(n)
        run = lambda k: subprocess.run([exe, str(n), str(cut)] + ["%d%d" % e for e in L[k][0]],
                                       check=True, capture_output=True, text=True).stdout.splitlines()
        with ThreadPoolExecutor(os.cpu_count()) as ex:
            res = dict(zip(L, ex.map(run, L)))
    r, N = math.comb(n - 1, 2), math.comb(n - 1, 3)
    labelled, best, total, classes = defaultdict(float), {}, 0, {}
    for k, lines in res.items():
        for l in lines:
            if l[0] == "H":
                f, ok, z, w, m = map(int, l.split()[1:])
                total += m
                labelled[f, ok] += L[k][1] * n * m / w      # w vertices could have played the role of vertex 0
                if ok:
                    best[f] = min(best.get(f, 10 ** 9), z)
            elif n == 8:
                _, f, z, *X = l.split()
                X = [tuple(map(int, s.split(","))) for s in X]
                key, aut = canonical(X)
                classes[key] = (int(z), aut, int(f), sorted(X))
    print(f"n={n}: {len(L)} links, {total} complexes checked")
    for (f, ok), c in sorted(labelled.items()):
        print(f"  {f} free edges, {'hypertree' if ok else 'not a hypertree'}: {c:.0f} labelled")
    for f, z in sorted(best.items()):
        print(f"  best average path with {f} free edges: {r - z / N:.6f}")
    if n == 8:
        with open(os.path.join(HERE, "n8_top_classes.csv"), "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["n", "avg_path", "torsion", "free_edges", "automorphisms", "labellings", "faces"])
            for z, aut, f, X in sorted(classes.values()):
                c = check(8, X)
                assert c["hypertree"] and c["zeros"] == z
                w.writerow([8, round(c["avg_path"], 6), c["torsion"], f, aut, 40320 // aut, " ".join("(%d,%d,%d)" % t for t in X)])
                print(f"  class: average {c['avg_path']:.4f}, torsion {c['torsion']}, {40320 // aut} labellings")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
