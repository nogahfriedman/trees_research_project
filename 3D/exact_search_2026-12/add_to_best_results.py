"""Add the optimal hypertrees to ../best_results.json through results_manager.py (safe to run again).

Sources: n8_top_classes.csv (best class only), hypertree_n9.csv, hypertrees_n14_to_n40.csv and
../../new_simulation/best_hypertrees_d2.json (n = 10-13; its n = 9 entry is not optimal). Every face list is checked exactly before it is added.
"""
import csv, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from verify import check, parse_faces
import results_manager as rm

rm.SAVE_TO_LIBRARY = False      # the library computes heavy invariants, too slow for large n
bases = {8: [parse_faces(next(csv.DictReader(open(os.path.join(HERE, "n8_top_classes.csv"))))["faces"])]}
old = json.load(open(os.path.join(HERE, "..", "..", "new_simulation", "best_hypertrees_d2.json")))
for n in range(10, 14):
    bases[n] = [[tuple(f) for f in old[str(n)]["faces"]]]
for name in ("hypertree_n9.csv", "hypertrees_n14_to_n40.csv"):
    for row in csv.DictReader(open(os.path.join(HERE, name))):
        bases.setdefault(int(row["n"]), []).append(parse_faces(row["faces"]))

for n, bs in sorted(bases.items()):
    N = math.comb(n - 1, 3)
    best = 19.6 if n == 8 else math.comb(n - 1, 2)
    for b in bs:
        r = check(n, b)
        assert r["hypertree"] and abs(r["avg_path"] - best) < 1e-9, (n, r)
    # results_manager counts cycles: path length + 1
    rm.check_and_update_result(n, round(best * N), best + 1, bs, auto_visualize=False)
rm.print_summary_table()
