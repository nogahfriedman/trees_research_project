"""
Results manager for simplicial tree matroid walks.

Maintains a persistent record of the best bases found across different vertex counts (n),
automatically updates the saved JSON when a better basis is found, and triggers link visualizations.
"""

import json
import os
import sys
from math import comb
from pathlib import Path
from datetime import datetime
from itertools import combinations
from typing import Optional, List, Tuple, Dict, Any

BASE_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BASE_DIR / "best_results.json"
VIS_DIR = BASE_DIR / "Links_visualization"
VIS_DIR.mkdir(parents=True, exist_ok=True)

# Every new record / tied basis is also stored in the hypertree library
# (deduplicated up to isomorphism, with invariants precomputed).
LIBRARY_DIR = BASE_DIR.parent / "new_simulation"
LIBRARY_FILE = LIBRARY_DIR / "hypertree_library.json"
SAVE_TO_LIBRARY = True


def is_valid_hypertree(faces, n: int) -> bool:
    """
    True iff `faces` is a 2-hypertree on n vertices: exactly C(n-1, 2) distinct
    triangles whose boundary columns are linearly independent (rank = #faces).
    Guards against rank-deficient bases slipping in through float tolerances.
    """
    import numpy as np
    faces = [tuple(sorted(int(v) for v in f)) for f in faces]
    if len(faces) != comb(n - 1, 2) or len(set(faces)) != len(faces):
        return False
    edges = list(combinations(range(n), 2))
    idx = {e: i for i, e in enumerate(edges)}
    B = np.zeros((len(edges), len(faces)))
    for j, (a, b, c) in enumerate(faces):
        B[idx[(b, c)], j] += 1
        B[idx[(a, c)], j] -= 1
        B[idx[(a, b)], j] += 1
    return int(np.linalg.matrix_rank(B)) == len(faces)


def save_to_library(bases_faces, n: int, source: str = "hopefully_fast", max_bases: int = 20) -> List[str]:
    """
    Add bases to new_simulation/hypertree_library.json. Isomorphic copies are
    merged automatically. Never raises: a problem here must not kill a long run.
    """
    if not SAVE_TO_LIBRARY or not bases_faces:
        return []
    try:
        if str(LIBRARY_DIR) not in sys.path:
            sys.path.insert(0, str(LIBRARY_DIR))
        from hypertree_library import HypertreeLibrary
        lib = HypertreeLibrary(LIBRARY_FILE)
        ids = []
        for b in bases_faces[:max_bases]:
            eid = lib.add(b, n, source=source, label=f"hopefully_fast n={n}",
                          tags=["hopefully_fast"], check=False, verbose=False)
            if eid not in ids:
                ids.append(eid)
        lib.save()
        print(f"[ResultsManager] Library: {', '.join(ids)}  ({LIBRARY_FILE.name})")
        return ids
    except Exception as e:
        print(f"[ResultsManager] Could not save to hypertree library: {e}")
        return []


def get_faces_map(n: int) -> Tuple[List[Tuple[int, int, int]], Dict[Tuple[int, int, int], int]]:
    """Returns all faces and a lookup dict from face tuple to column index."""
    faces = list(combinations(range(n), 3))
    face_map = {f: i for i, f in enumerate(faces)}
    return faces, face_map


# Initial seed data from historical findings
INITIAL_RECORDS: Dict[str, Any] = {
    "4": {
        "n": 4,
        "max_score": 0,
        "max_avg": 4.0,
        "best_basis_faces": [[0, 1, 2], [0, 1, 3], [0, 2, 3]],
        "best_basis_indices": [0, 1, 2],
        "all_best_bases_faces": [[[0, 1, 2], [0, 1, 3], [0, 2, 3]]],
        "num_best_bases": 1,
        "updated_at": "historical",
        "source": "ground_truth"
    },
    "5": {
        "n": 5,
        "max_score": 0,
        "max_avg": 5.0,
        "best_basis_faces": [[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 2, 3], [1, 2, 4], [2, 3, 4]],
        "best_basis_indices": [0, 1, 2, 3, 7, 9],
        "all_best_bases_faces": [[[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 2, 3], [1, 2, 4], [2, 3, 4]]],
        "num_best_bases": 1,
        "updated_at": "historical",
        "source": "ground_truth"
    },
    "6": {
        "n": 6,
        "max_score": 100,
        "max_avg": 11.0,
        "best_basis_faces": [
            [0, 1, 2], [0, 1, 3], [0, 2, 4], [0, 3, 5], [0, 4, 5],
            [1, 2, 5], [1, 3, 4], [1, 4, 5], [2, 3, 4], [2, 3, 5]
        ],
        "best_basis_indices": [0, 1, 4, 7, 9, 12, 13, 15, 16, 17],
        "all_best_bases_faces": [
            [
                [0, 1, 2], [0, 1, 3], [0, 2, 4], [0, 3, 5], [0, 4, 5],
                [1, 2, 5], [1, 3, 4], [1, 4, 5], [2, 3, 4], [2, 3, 5]
            ]
        ],
        "num_best_bases": 1,
        "updated_at": "historical",
        "source": "RP^2 triangulation"
    },
    "7": {
        "n": 7,
        "max_score": 243,
        "max_avg": 13.15,
        "best_basis_faces": [
            [0, 1, 3], [0, 1, 4], [0, 2, 5], [0, 2, 6], [0, 3, 5],
            [0, 4, 5], [0, 4, 6], [1, 2, 4], [1, 2, 5], [1, 2, 6],
            [1, 3, 6], [2, 3, 4], [2, 3, 5], [3, 4, 6], [3, 5, 6]
        ],
        "best_basis_indices": [1, 2, 7, 8, 11, 13, 14, 16, 17, 18, 22, 25, 26, 32, 34],
        "all_best_bases_faces": [
            [
                [0, 1, 3], [0, 1, 4], [0, 2, 5], [0, 2, 6], [0, 3, 5],
                [0, 4, 5], [0, 4, 6], [1, 2, 4], [1, 2, 5], [1, 2, 6],
                [1, 3, 6], [2, 3, 4], [2, 3, 5], [3, 4, 6], [3, 5, 6]
            ]
        ],
        "num_best_bases": 1,
        "updated_at": "historical",
        "source": "stochastic_search"
    },
    "8": {
        "n": 8,
        "max_score": 683,
        "max_avg": 20.514286,
        "best_basis_faces": [
            [0, 1, 3], [0, 1, 6], [0, 2, 4], [0, 2, 7], [0, 3, 5],
            [0, 4, 5], [0, 5, 6], [0, 6, 7], [1, 2, 4], [1, 2, 5],
            [1, 3, 7], [1, 4, 6], [1, 5, 7], [2, 3, 6], [2, 3, 7],
            [2, 5, 6], [2, 5, 7], [3, 4, 5], [3, 4, 6], [4, 5, 7],
            [4, 6, 7]
        ],
        "best_basis_indices": [1, 4, 7, 10, 12, 15, 18, 20, 22, 23, 29, 31, 34, 38, 39, 43, 44, 46, 47, 53, 54],
        "all_best_bases_faces": [
            [
                [0, 1, 3], [0, 1, 6], [0, 2, 4], [0, 2, 7], [0, 3, 5],
                [0, 4, 5], [0, 5, 6], [0, 6, 7], [1, 2, 4], [1, 2, 5],
                [1, 3, 7], [1, 4, 6], [1, 5, 7], [2, 3, 6], [2, 3, 7],
                [2, 5, 6], [2, 5, 7], [3, 4, 5], [3, 4, 6], [4, 5, 7],
                [4, 6, 7]
            ]
        ],
        "num_best_bases": 1,
        "updated_at": "historical",
        "source": "stochastic_search"
    },
    "9": {
        "n": 9,
        "max_score": 1407,
        "max_avg": 26.125000,
        "best_basis_faces": [
            [0, 1, 2], [0, 1, 6], [0, 1, 8], [0, 2, 4], [0, 3, 5],
            [0, 3, 7], [0, 3, 8], [0, 4, 5], [0, 6, 7], [1, 2, 3],
            [1, 2, 8], [1, 3, 5], [1, 3, 6], [1, 4, 6], [1, 4, 7],
            [1, 5, 6], [1, 5, 7], [1, 7, 8], [2, 3, 7], [2, 4, 6],
            [2, 5, 6], [2, 5, 7], [2, 5, 8], [2, 6, 8], [3, 4, 7],
            [3, 4, 8], [4, 5, 8], [6, 7, 8]
        ],
        "best_basis_indices": [0, 4, 6, 9, 15, 17, 18, 20, 27, 28, 33, 36, 37, 42, 43, 46, 47, 52, 55, 59, 63, 64, 65, 68, 71, 72, 78, 83],
        "all_best_bases_faces": [
            [
                [0, 1, 2], [0, 1, 6], [0, 1, 8], [0, 2, 4], [0, 3, 5],
                [0, 3, 7], [0, 3, 8], [0, 4, 5], [0, 6, 7], [1, 2, 3],
                [1, 2, 8], [1, 3, 5], [1, 3, 6], [1, 4, 6], [1, 4, 7],
                [1, 5, 6], [1, 5, 7], [1, 7, 8], [2, 3, 7], [2, 4, 6],
                [2, 5, 6], [2, 5, 7], [2, 5, 8], [2, 6, 8], [3, 4, 7],
                [3, 4, 8], [4, 5, 8], [6, 7, 8]
            ]
        ],
        "num_best_bases": 1,
        "updated_at": "historical",
        "source": "stochastic_search"
    },
    "10": {
        "n": 10,
        "max_score": 2603,
        "max_avg": 31.988095,
        "best_basis_faces": [
            [0, 1, 2], [0, 1, 4], [0, 1, 7], [0, 2, 3], [0, 2, 6],
            [0, 3, 4], [0, 3, 9], [0, 5, 6], [0, 5, 8], [0, 7, 8],
            [0, 8, 9], [1, 2, 8], [1, 3, 5], [1, 3, 6], [1, 3, 8],
            [1, 4, 6], [1, 4, 9], [1, 5, 7], [1, 7, 9], [2, 3, 5],
            [2, 3, 6], [2, 3, 7], [2, 4, 5], [2, 4, 9], [2, 7, 8],
            [2, 8, 9], [3, 4, 7], [3, 4, 8], [3, 5, 9], [3, 7, 9],
            [4, 5, 7], [4, 5, 8], [4, 6, 8], [5, 6, 9], [6, 7, 8],
            [6, 7, 9]
        ],
        "best_basis_indices": [0, 2, 5, 8, 11, 15, 20, 29, 31, 38, 41, 47, 51, 52, 54, 58, 61, 64, 71, 73, 74, 75, 78, 82, 91, 93, 96, 97, 102, 107, 110, 111, 113, 116, 118, 119],
        "all_best_bases_faces": [
            [
                [0, 1, 2], [0, 1, 4], [0, 1, 7], [0, 2, 3], [0, 2, 6],
                [0, 3, 4], [0, 3, 9], [0, 5, 6], [0, 5, 8], [0, 7, 8],
                [0, 8, 9], [1, 2, 8], [1, 3, 5], [1, 3, 6], [1, 3, 8],
                [1, 4, 6], [1, 4, 9], [1, 5, 7], [1, 7, 9], [2, 3, 5],
                [2, 3, 6], [2, 3, 7], [2, 4, 5], [2, 4, 9], [2, 7, 8],
                [2, 8, 9], [3, 4, 7], [3, 4, 8], [3, 5, 9], [3, 7, 9],
                [4, 5, 7], [4, 5, 8], [4, 6, 8], [5, 6, 9], [6, 7, 8],
                [6, 7, 9]
            ]
        ],
        "num_best_bases": 1,
        "updated_at": "historical",
        "source": "stochastic_search"
    }
}


def load_all_results() -> Dict[str, Any]:
    """Loads all records from best_results.json. Initializes from seed data if missing."""
    if not RESULTS_FILE.exists():
        save_all_results(INITIAL_RECORDS)
        return INITIAL_RECORDS.copy()

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Ensure any missing historical keys are present
            modified = False
            for k, v in INITIAL_RECORDS.items():
                if k not in data:
                    data[k] = v
                    modified = True
            if modified:
                save_all_results(data)
            return data
    except Exception as e:
        print(f"[ResultsManager] Warning: Error loading {RESULTS_FILE}: {e}. Using seed data.")
        return INITIAL_RECORDS.copy()


def save_all_results(data: Dict[str, Any]) -> None:
    """Saves records dictionary to best_results.json."""
    temp_file = RESULTS_FILE.with_suffix(".tmp")
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    temp_file.replace(RESULTS_FILE)


def get_best_result(n: int) -> Optional[Dict[str, Any]]:
    """Returns the best record for n vertices, or None if none recorded."""
    records = load_all_results()
    return records.get(str(n))


def get_best_basis_indices(n: int) -> Optional[List[int]]:
    """Returns the list of column indices for the best known basis of n vertices."""
    res = get_best_result(n)
    if not res:
        return None
    if "best_basis_indices" in res and res["best_basis_indices"]:
        return list(res["best_basis_indices"])
    if "best_basis_faces" in res and res["best_basis_faces"]:
        _, face_map = get_faces_map(n)
        return sorted([face_map[tuple(sorted(f))] for f in res["best_basis_faces"]])
    return None


def trigger_visualization(faces: List[List[int]], n: int, max_score: int, max_avg: float, show: bool = False) -> str:
    """Helper to render and save link visualization using links_visualization.py."""
    try:
        from links_visualization import visualize_links
        img_name = f"link_visualization_opt{n}.png"
        img_path = str(VIS_DIR / img_name)
        visualize_links(
            faces=faces,
            num_vertices=n,
            filename=img_path,
            show_center_connections=True,
            show=show
        )
        return img_path
    except Exception as e:
        print(f"[ResultsManager] Could not generate visualization: {e}")
        return ""


def check_and_update_result(
    n: int,
    max_score: int,
    max_avg: float,
    best_bases_faces: List[List[Tuple[int, int, int]]],
    best_bases_indices: Optional[List[List[int]]] = None,
    trials: int = 0,
    auto_visualize: bool = True
) -> Dict[str, Any]:
    """
    Checks if a newly found result beats or ties the stored record for n vertices.
    If better: updates best_results.json and automatically saves the link visualization!
    If tied: adds new unique bases to the record.
    If lower: keeps existing record.
    """
    records = load_all_results()
    key = str(n)
    current = records.get(key)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Canonicalize faces: list of lists of sorted tuples
    canonical_bases_faces = [
        sorted([tuple(sorted(f)) for f in b])
        for b in best_bases_faces
    ]
    # Drop anything that is not actually a hypertree (rank deficient bases
    # can get a meaningless score from the float solve and look like a record).
    valid_bases = [b for b in canonical_bases_faces if is_valid_hypertree(b, n)]
    if len(valid_bases) < len(canonical_bases_faces):
        print(f"[ResultsManager] WARNING: dropped {len(canonical_bases_faces) - len(valid_bases)} "
              f"basis/bases for n={n} that are NOT hypertrees (rank deficient).")
    if not valid_bases:
        print(f"[ResultsManager] No valid hypertree in this result for n={n}; nothing saved.")
        return {"status": "invalid", "improved": False}
    canonical_bases_faces = valid_bases

    # Pick the first one as primary; indices always recomputed from it
    primary_faces = canonical_bases_faces[0]
    _, face_map = get_faces_map(n)
    primary_indices = sorted([face_map[f] for f in primary_faces])

    if current is None or max_avg > (current.get("max_avg", 0.0) + 1e-6):
        # NEW RECORD!
        old_avg = current.get("max_avg", 0.0) if current else 0.0
        records[key] = {
            "n": n,
            "max_score": max_score,
            "max_avg": max_avg,
            "best_basis_faces": [list(f) for f in primary_faces],
            "best_basis_indices": primary_indices,
            "all_best_bases_faces": [[list(f) for f in b] for b in canonical_bases_faces],
            "num_best_bases": len(canonical_bases_faces),
            "updated_at": now_str,
            "trials_run": trials
        }
        save_all_results(records)

        print("\n" + "=" * 65)
        print(f"★ NEW ALL-TIME BEST RECORD FOR n={n}! ★")
        print(f"  Old avg cycle : {old_avg:.6f}")
        print(f"  New avg cycle : {max_avg:.6f}  (Score: {max_score})")
        print(f"  Saved to      : {RESULTS_FILE}")
        print("=" * 65)

        save_to_library(canonical_bases_faces, n, source=f"hopefully_fast {now_str}")

        vis_path = ""
        if auto_visualize and primary_faces:
            vis_path = trigger_visualization(primary_faces, n, max_score, max_avg, show=False)
            if vis_path:
                print(f"  Visualization updated: {vis_path}")

        return {
            "status": "new_best",
            "improved": True,
            "old_avg": old_avg,
            "new_avg": max_avg,
            "vis_path": vis_path
        }

    elif abs(max_avg - current.get("max_avg", 0.0)) <= 1e-6:
        # TIED RECORD - merge unique bases
        existing_bases = current.get("all_best_bases_faces", [])
        existing_sets = {frozenset(tuple(f) for f in b) for b in existing_bases}
        added = 0
        new_bases = []
        for b in canonical_bases_faces:
            b_set = frozenset(b)
            if b_set not in existing_sets:
                existing_bases.append([list(f) for f in b])
                existing_sets.add(b_set)
                new_bases.append(b)
                added += 1
        save_to_library(new_bases, n, source=f"hopefully_fast tie {now_str}")

        current["all_best_bases_faces"] = existing_bases
        current["num_best_bases"] = len(existing_bases)
        current["updated_at"] = now_str
        records[key] = current
        save_all_results(records)

        print(f"\n[ResultsManager] Tied record for n={n} ({max_avg:.6f}). Added {added} new unique basis types. Total: {len(existing_bases)}")
        return {
            "status": "tied",
            "improved": False,
            "new_bases_added": added,
            "total_bases": len(existing_bases)
        }

    else:
        # LOWER
        print(f"\n[ResultsManager] Record for n={n} unchanged. Best is {current.get('max_avg', 0.0):.6f} (current run: {max_avg:.6f})")
        return {
            "status": "lower",
            "improved": False,
            "best_avg": current.get("max_avg", 0.0)
        }


def print_summary_table():
    """Prints a formatted summary of all stored records."""
    records = load_all_results()
    print("\n" + "=" * 65)
    print("CURRENT BEST BASES SUMMARY ACROSS ALL n")
    print("=" * 65)
    print(f"{'n':<4} | {'Max Avg Cycle':<15} | {'Max Score':<10} | {'Bases':<6} | {'Last Updated'}")
    print("-" * 65)
    for k in sorted(records.keys(), key=lambda x: int(x)):
        r = records[k]
        print(f"{r['n']:<4} | {r['max_avg']:<15.6f} | {r.get('max_score', 0):<10} | {r.get('num_best_bases', 1):<6} | {r.get('updated_at', 'historical')}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Manage and visualize best bases records.")
    parser.add_argument("--list", action="store_true", help="List summary of all best records")
    parser.add_argument("--visualize", "-v", type=int, help="Visualize links for a specific n")
    args = parser.parse_args()

    if args.list or (args.visualize is None):
        print_summary_table()

    if args.visualize is not None:
        rec = get_best_result(args.visualize)
        if rec and "best_basis_faces" in rec:
            print(f"Visualizing links for n={args.visualize} (Avg: {rec['max_avg']:.6f})...")
            trigger_visualization(rec["best_basis_faces"], args.visualize, rec.get("max_score", 0), rec["max_avg"], show=True)
        else:
            print(f"No saved record found for n={args.visualize}.")
