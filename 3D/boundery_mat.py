import numpy as np
import random
import time
from itertools import combinations
from scipy.linalg import qr, solve_triangular
from scipy.sparse import lil_matrix, csc_matrix
import multiprocessing as mp
from typing import Optional

SECRET_SEED = 42
BEST_KNOWN_BASIS = [1, 5, 6, 8, 15, 16, 17, 18, 22, 23, 26, 28, 33, 35, 38, 41, 42, 44, 46, 50, 51]


def create_2d_boundary_sparse(n: int):
    """
    Build the 2D boundary matrix ∂₂ : C₂ → C₁ in sparse form.
    Rows = edges (n choose 2), Cols = faces (n choose 3).
    Each column has exactly 3 nonzeros (±1).
    Returns dense float64 array and the edge/face index lists.
    """
    edges = list(combinations(range(n), 2))
    faces = list(combinations(range(n), 3))
    edge_idx = {e: i for i, e in enumerate(edges)}

    m = len(edges)   # rows
    l = len(faces)   # cols

    M = lil_matrix((m, l), dtype=np.float64)

    for b, (i, j, k) in enumerate(faces):
        # ∂₂ of [i,j,k] = [j,k] - [i,k] + [i,j]
        M[edge_idx[(i, j)], b] =  1.0
        M[edge_idx[(i, k)], b] = -1.0
        M[edge_idx[(j, k)], b] =  1.0

    return np.asarray(M.todense(), dtype=np.float64), edges, faces

def find_initial_basis(M: np.ndarray) -> list[int]:
    """
    Use column-pivoted QR to find a maximal linearly independent set of columns.
    This gives us the first valid basis without any rejection sampling.

    Reference: Golub & Van Loan (2013) §5.4 — rank-revealing QR.
    """
    _, _, pivot = qr(M, pivoting=True)
    rank = np.linalg.matrix_rank(M)
    return sorted(pivot[:rank].tolist())



def find_random_initial_basis(M: np.ndarray, rank: int) -> list[int]:
    """
    Randomly sample columns until we get a full-rank set.
    This is a fallback if pivoted QR fails (should be rare for small n).
    """
    n_cols = M.shape[1]
    while True:
        candidate = sorted(random.sample(range(n_cols), rank))
        if np.linalg.matrix_rank(M[:, candidate]) == rank:
            return candidate    

