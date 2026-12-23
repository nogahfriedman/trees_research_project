"""Independent exact check of the hypertrees in a CSV file (columns n and faces).

usage: python verify.py [hypertrees_n14_to_n40.csv] [--max-n 40]

For each hypertree the reduced boundary matrix is rebuilt from the face list and T = B^-1 G is computed
modulo a prime near 2^31. A nonzero determinant and no zero entry modulo p prove, over Q, that it is a
hypertree and that every path has the maximal length. The torsion is the exact |det B| (Chinese remainders).
"""
import argparse, csv, math, os
from itertools import combinations
import numpy as np


def primes_below(x, k):
    out = []
    while len(out) < k:
        x -= 1
        if x % 2 and all(x % q for q in range(3, int(x ** .5) + 1, 2)):
            out.append(x)
    return out


PRIMES = primes_below(2 ** 31 - 1, 60)


def setup(n, idx):
    """All triangles F, B (columns in idx) and G (the rest); rows are the edges that miss vertex 0."""
    F = list(combinations(range(n), 3))
    E = {e: i for i, e in enumerate(combinations(range(1, n), 2))}
    A = np.zeros((len(E), len(F)), dtype=np.int64)
    for j, (a, b, c) in enumerate(F):
        for e, s in (((b, c), 1), ((a, c), -1), ((a, b), 1)):
            if e in E:
                A[E[e], j] = s
    S = set(idx)
    return F, A[:, idx], A[:, [j for j in range(len(F)) if j not in S]]


def eliminate(B, G, p):
    """Gauss-Jordan mod p: (det B, B^-1 G). With G=None only the determinant is computed."""
    M = (np.concatenate([B, G], 1) if G is not None else B) % p
    r, det = B.shape[0], 1
    for k in range(r):
        nz = np.nonzero(M[k:, k])[0]
        if len(nz) == 0:
            return 0, None
        q = k + nz[0]
        if q != k:
            M[[k, q]] = M[[q, k]]
            det = -det
        pv = int(M[k, k])
        det = det * pv % p
        M[k, k:] = M[k, k:] * pow(pv, -1, p) % p
        rows = np.nonzero(M[:, k])[0]
        rows = rows[rows != k] if G is not None else rows[rows > k]
        M[rows, k:] = (M[rows, k:] - M[rows, k][:, None] * M[k, k:][None, :] % p) % p
    return det % p, M[:, r:]


def torsion(B):
    """Exact |det B|, using the Hadamard bound 3^(r/2)."""
    need, x, m, i = B.shape[0] / 2 * math.log2(3) + 2, 0, 1, 0
    while math.log2(m) < need:
        i += 1
        p = PRIMES[i]
        d, _ = eliminate(B, None, p)
        x += m * ((d - x) * pow(m, -1, p) % p)
        m *= p
    return min(x, m - x)


def parse_faces(s):
    return [tuple(map(int, t.strip("()").split(","))) for t in s.split()]


def check(n, faces):
    pos = {f: i for i, f in enumerate(combinations(range(n), 3))}
    F, B, G = setup(n, sorted(pos[tuple(sorted(f))] for f in faces))
    if B.shape[0] != B.shape[1]:
        return dict(hypertree=False)
    d, T = eliminate(B, G, PRIMES[0])
    if d == 0:
        return dict(hypertree=False)
    return dict(hypertree=True, max_possible=B.shape[0], avg_path=float((T != 0).sum() / G.shape[1]),
                zeros=int((T == 0).sum()), torsion=torsion(B))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hypertrees_n14_to_n40.csv"))
    ap.add_argument("--max-n", type=int, default=40)
    a = ap.parse_args()
    ok = total = 0
    for row in csv.DictReader(open(a.csv)):
        n = int(row["n"])
        if n > a.max_n:
            continue
        r = check(n, parse_faces(row["faces"]))
        good = r["hypertree"] and abs(r["avg_path"] - float(row["avg_path"])) < 1e-6 and r["torsion"] == int(row["torsion"])
        ok, total = ok + good, total + 1
        print(n, r, "OK" if good else "MISMATCH", flush=True)
    print(f"{ok} of {total} rows confirmed")
    raise SystemExit(ok != total)
