"""Patterns in the optimal hypertrees (free edges, edge degrees, coefficients +-1, torsion).

usage: python analyze_patterns.py            statistics of hypertrees_n14_to_n40.csv
       python analyze_patterns.py climb      also runs the torsion climb alone (needs g++, about 1 minute);
                                             it is time-limited, so the number of runs depends on the machine
"""
import csv, math, os, subprocess, sys, tempfile
from collections import Counter
from itertools import combinations
import numpy as np
from verify import parse_faces

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "hypertrees_n14_to_n40.csv"))))
print("examples with coefficients +-1:", [(int(x["n"]), int(x["torsion"]), int(x["coeff_pm1"])) for x in rows if int(x["coeff_pm1"])])
print("even torsion, n <= 31:", sum(int(x["torsion"]) % 2 == 0 for x in rows if int(x["n"]) <= 31), "of", sum(int(x["n"]) <= 31 for x in rows))
for lo, hi in ((14, 17), (18, 22), (23, 28), (29, 40)):
    d = Counter()
    for x in rows:
        if lo <= int(x["n"]) <= hi:
            d.update(Counter(e for f in parse_faces(x["faces"]) for e in combinations(f, 2)).values())
    s = sum(d.values())
    mu = sum(k * c for k, c in d.items()) / s - 2
    print(f"n={lo}-{hi} triangles per edge:", {k: round(d[k] / s, 3) for k in sorted(d)},
          f"| 2+Poisson({mu:.3f}):", {k + 2: round(math.exp(-mu) * mu ** k / math.factorial(k), 3) for k in range(5)})

if "climb" in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "climb")
        subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-o", exe, os.path.join(HERE, "climb_search.cpp")], check=True)
        for n in range(10, 29, 2):
            r, N, F = math.comb(n - 1, 2), math.comb(n - 1, 3), list(combinations(range(n), 3))
            out = subprocess.run([exe, str(n), "7", "6", "1000000", "climb"], capture_output=True, text=True).stdout
            z, lt, forced = [], [], []
            for l in out.splitlines()[:400]:
                a, _, b = l.partition(" F")
                a, idx = a.split(), list(map(int, b.split()))
                free = sum(v == 1 for v in Counter(e for j in idx for e in combinations(F[j], 2)).values())
                z.append(int(a[2])); lt.append(float(a[3])); forced.append(free * (N - (n - 3)))
            print(f"climb only n={n}: {len(z)} runs, average/maximum {1 - np.mean(z) / (r * N):.3f}, ln(torsion)/r {np.mean(lt) / r:.3f}, "
                  f"share of zeros forced by free edges {sum(forced) / max(1, sum(z)):.2f}")
