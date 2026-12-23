# Exact search: n = 8 solved, and optimal hypertrees up to n = 40 (December 2026)

Average path length = `max_avg` in `best_results.json` minus 1 (that file counts the cycle, including the missing face).
The largest possible path length is r = C(n-1, 2).

| n | largest average path | maximum r | status |
|---|---|---|---|
| 8 | 19.60 | 21 | proved (computer-assisted), unique up to relabelling |
| 9-35, 40 | r | r | optimal: every path uses all faces (n = 10-13 found in October) |

These scripts and notes were produced by Claude in a chat with Nogah on 2026-12-23.

## Files
| file | what it does |
|---|---|
| `hypertrees_n14_to_n40.csv` | 46 optimal hypertrees: faces, torsion, edge degrees |
| `hypertree_n9.csv` | an optimal hypertree for n = 9 |
| `n8_top_classes.csv` | the 5 best hypertrees for n = 8 |
| `climb_search.cpp` | the search for large n: climb torsion, then remove zeros |
| `exhaustive_n8.cpp`, `run_exhaustive.py` | the n = 8 proof |
| `add_to_best_results.py` | added these records to `../best_results.json` (n = 8-35, 40) |
| `verify.py` | independent exact check of any CSV of hypertrees |
| `crosscheck_n7.cpp`, `crosscheck_n8.cpp` | plain counts without the shortcut used in the proof |
| `analyze_patterns.py` | the statistics quoted in the notes |
| `notes/` | the results and the proof, written out |

## Run
Needs Python 3.8+ with numpy, and g++ on a 64-bit Intel or AMD machine (on others, drop `-march=native` if g++ rejects it).

    python run_exhaustive.py 8            # the n = 8 proof, under a minute
    python verify.py                      # check all 46 large examples
    python analyze_patterns.py climb      # the patterns
    g++ -O3 -march=native -ffast-math -o climb_search climb_search.cpp
    ./climb_search 20 1 60 3              # n=20, seed 1, 60 seconds, stop after 3 optimal hypertrees

The n = 14-20 examples came from an earlier version of `climb_search.cpp`. It let rounding errors build up
for n >= 22, and the version here fixes that. All 46 examples pass the exact check.

## Not checked twice
The n = 8 count with exactly one free edge was computed by one method only. The count with no free edges was confirmed by a second.
