"""
Hypertree search by exact tableau pivoting + simulated annealing.

Idea
----
For a hypertree X (a basis of the column space of the boundary matrix ∂_d),
keep the TABLEAU  T = B^{-1} G  of shape (r x N), where
    r = C(n-1, d)      d-faces in X (basis)
    N = C(n, d+1) - r  d-faces not in X
Column q of T is the unique filling of ∂(non-face q) by faces of X, so
    path length of non-face q  = number of nonzeros in column q
    score (sum of path lengths) = nnz(T)
    average path length         = nnz(T) / N
    (average cycle size, as in hopefully_fast.py = nnz(T)/N + 1)

Moves (basis exchange)
----------------------
Non-face q can replace basis face p  <=>  T[p, q] != 0  (p is in q's circuit).
So we only ever propose valid swaps (no rank checks, no rejections), and
the swap itself is one simplex-style pivot of T, costing O(r*N) — no QR.

Exactness
---------
All arithmetic is mod a 31-bit prime, so there is no floating-point drift
and no tolerance. (Over Q the entries are small rationals; a nonzero entry
can only vanish mod p if p divides its numerator/denominator — vanishingly
unlikely for p ~ 2^31. Best results are re-checked in floating point.)

Works for any dimension d (default 2).
"""

import math
import time
import random
from itertools import combinations

import numpy as np

P = 2_147_483_647  # 2^31 - 1, products fit in int64


# ─────────────────────────────────────────────────────────────────────────────
# Setup: start from the hyperstar (cone from vertex 0); its tableau is explicit
# ─────────────────────────────────────────────────────────────────────────────

def star_tableau(n, d=2):
    """
    Basis  = all d-faces containing vertex 0.
    For a non-face tau = (v_0..v_d) (0 not in tau):
        ∂tau = sum_i (-1)^i ∂(0 * (tau \\ v_i))
    so its column has (-1)^i at face (0,)+tau\\v_i.
    """
    faces = list(combinations(range(n), d + 1))
    basis = [f for f in faces if f[0] == 0]
    nonbasis = [f for f in faces if f[0] != 0]
    row_of = {f: i for i, f in enumerate(basis)}
    T = np.zeros((len(basis), len(nonbasis)), dtype=np.int64)
    for q, tau in enumerate(nonbasis):
        for i in range(d + 1):
            rho = tau[:i] + tau[i + 1:]
            T[row_of[(0,) + rho], q] = 1 if i % 2 == 0 else P - 1
    return basis, nonbasis, T


def pivot(T, p, q):
    """Swap basis row p with non-basis column q. Returns new tableau (mod P)."""
    a_inv = pow(int(T[p, q]), P - 2, P)
    rowp = (T[p] * a_inv) % P
    colq = T[:, q].copy()
    Tn = (T - (colq[:, None] * rowp[None, :]) % P) % P
    Tn[p] = rowp
    Tn[:, q] = ((P - colq) * a_inv) % P
    Tn[p, q] = a_inv
    return Tn


# ─────────────────────────────────────────────────────────────────────────────
# Simulated annealing
# ─────────────────────────────────────────────────────────────────────────────

def anneal(n, d=2, steps=200_000, t_start=None, t_end=0.05, seed=0,
           start=None, verbose=True):
    """
    Maximize nnz(T) (= sum of path lengths) by Metropolis moves with a
    geometric cooling schedule. Returns (best_score, best_basis, info).
    `start` = optional (basis, nonbasis, T) to continue from.
    """
    rng = random.Random(seed)
    basis, nonbasis, T = start if start is not None else star_tableau(n, d)
    basis, nonbasis, T = list(basis), list(nonbasis), T.copy()
    r, N = T.shape
    score = int(np.count_nonzero(T))
    best = (score, sorted(basis))
    if t_start is None:
        t_start = max(1.0, 0.02 * N)   # temperature in units of nnz
    cool = (t_end / t_start) ** (1.0 / max(1, steps))
    temp = t_start
    accepted = 0
    t0 = time.time()

    for step in range(steps):
        q = rng.randrange(N)
        rows = np.flatnonzero(T[:, q])          # q's fundamental circuit
        k = rng.randrange(len(rows))
        p = int(rows[k])
        # Only rows in the circuit change, so pivot just those rows.
        new_rows = pivot(T[rows], k, q)
        s = score + int(np.count_nonzero(new_rows)) - int(np.count_nonzero(T[rows]))
        if s >= score or rng.random() < math.exp((s - score) / temp):
            T[rows] = new_rows
            score = s
            basis[p], nonbasis[q] = nonbasis[q], basis[p]
            accepted += 1
            if score > best[0]:
                best = (score, sorted(basis))
        temp *= cool
        if verbose and (step + 1) % max(1, steps // 10) == 0:
            el = time.time() - t0
            print(f"  step {step+1:>9,} | {(step+1)/el:,.0f} steps/s | "
                  f"T={temp:7.3f} | cur avg={score/N:.4f} | best avg={best[0]/N:.4f}")

    info = dict(steps=steps, seconds=time.time() - t0, accept_rate=accepted / steps)
    return best[0], best[1], info


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics for a found hypertree
# ─────────────────────────────────────────────────────────────────────────────

def _boundary_col(face, ridx):
    v = np.zeros(len(ridx))
    for i in range(len(face)):
        v[ridx[face[:i] + face[i + 1:]]] += (-1) ** i
    return v


def describe(n, basis, d=2):
    """
    Float re-check of path lengths + structural invariants:
      - path-length histogram over all non-faces
      - (d-1)-face degree histogram
      - |H_{d-1}(X; Z)| via Kalai: |det| of boundary restricted to
        (d-1)-faces avoiding vertex 0  (square C(n-1,d) matrix)
    """
    ridges = list(combinations(range(n), d))
    ridx = {f: i for i, f in enumerate(ridges)}
    faces = list(combinations(range(n), d + 1))
    bset = set(map(tuple, basis))
    B = np.array([_boundary_col(f, ridx) for f in basis]).T
    lengths = []
    for f in faces:
        if f in bset:
            continue
        x, *_ = np.linalg.lstsq(B, _boundary_col(f, ridx), rcond=None)
        lengths.append(int((np.abs(x) > 1e-8).sum()))
    keep = [i for i, rgd in enumerate(ridges) if rgd[0] != 0]
    torsion = round(abs(np.linalg.det(B[keep])))
    deg = {}
    for f in basis:
        for i in range(d + 1):
            k = f[:i] + f[i + 1:]
            deg[k] = deg.get(k, 0) + 1
    deg_hist = {}
    for rgd in ridges:
        c = deg.get(rgd, 0)
        deg_hist[c] = deg_hist.get(c, 0) + 1
    hist = {}
    for L in lengths:
        hist[L] = hist.get(L, 0) + 1
    return dict(avg_path=sum(lengths) / len(lengths), max_path=max(lengths),
                path_hist=dict(sorted(hist.items())),
                ridge_degree_hist=dict(sorted(deg_hist.items())),
                torsion=torsion)


if __name__ == "__main__":
    n, d = 8, 2
    r = math.comb(n - 1, d)
    print(f"n={n}, d={d}, |X|={r}, max possible path length={r}")
    score, basis, info = anneal(n, d, steps=100_000, seed=1)
    print(info)
    print("best avg path length:", score / (math.comb(n, d + 1) - r))
    print(describe(n, basis, d))
    print("faces:", basis)
