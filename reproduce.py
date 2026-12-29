"""Counts the ties in AP50 that hide different certificates, and tells how often each number names the better detector.

    python reproduce.py [FOLDER]      FOLDER holds source_data/ (default: this folder); a few seconds

The numbers come from one half of the COCO validation images, the certificates from the other half. S and T are errors: small is good."""
import csv
import math
import sys
from itertools import combinations
from pathlib import Path

from scipy.stats import fisher_exact

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
NUMBERS = {"AP50": ("ap50_a", 1), "AP": ("ap_a", 1), "AP75": ("ap75_a", 1), "S": ("s_a", -1), "T": ("tolerance_a", -1)}


def read():
    """{condition: {detector: row}}; an empty number means that no tolerance keeps the limits and becomes infinite."""
    out = {}
    with open(FOLDER / "source_data/cells.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            words = ("detector", "line", "kind", "condition")
            out.setdefault(r["condition"], {})[r["detector"]] = {k: v if k in words else float(v) if v else math.inf for k, v in r.items()}
    return out


def tie(x, y):
    """Detectors of different design within one point of AP50."""
    return x["line"] != y["line"] and abs(x["ap50_a"] - y["ap50_a"]) <= 0.01 + 1e-12


def differ(x, y):
    """The shares of calibrations that end with a certificate differ by 20 points or more, or the median tolerances by a factor of 1.25 or more.
    The tolerances count if both detectors are certified in at least a fifth of the 1,000 calibrations."""
    m, n = x["issued"], y["issued"]
    if abs(m - n) >= 200 and fisher_exact([[m, 1000 - m], [n, 1000 - n]])[1] < 0.05:
        return True
    low, high = sorted((x["tolerance"], y["tolerance"]))
    return min(m, n) >= 200 and high >= 1.25 * low - 1e-12


def better(x, y):
    """1 if the first certificate is the better one, -1 if the second is: issued more often by 5 points or more, otherwise with the smaller tolerance."""
    if abs(x["issued"] - y["issued"]) >= 50:
        return 1 if x["issued"] > y["issued"] else -1
    return (x["tolerance"] < y["tolerance"]) - (x["tolerance"] > y["tolerance"])


def right(x, y, key, sign, order):
    """1 if this number of the two rows prefers the better detector, 0 if the other one; equal numbers count one half."""
    choice = sign * ((x[key] > y[key]) - (x[key] < y[key]))
    return 0.5 if choice == 0 else float(choice == order)


def show(title, ties, cases):
    print(f"{title}\n  ties {ties:,}, different certificates {len(cases):,} ({100 * len(cases) / ties:.1f}%)")
    print("  better detector named by " + ", ".join(f"{name} {100 * sum(right(a, b, *NUMBERS[name], order) for a, b, order in cases) / len(cases):.1f}%" for name in NUMBERS))


if __name__ == "__main__":
    rows = read()
    for title, conditions in (("Clean images", ["clean"]), ("Corrupted images", [c for c in rows if c != "clean"])):
        ties = [(x, y) for c in conditions for x, y in combinations(rows[c].values(), 2) if tie(x, y)]
        show(title, len(ties), [(x, y, better(x, y)) for x, y in ties if differ(x, y)])
    clean, ties, cases = rows["clean"], 0, []
    for c in (c for c in rows if c.endswith(("-1", "-3"))):
        for a, b in combinations(clean, 2):
            if tie(clean[a], clean[b]) and a in rows[c] and b in rows[c]:
                x, y = rows[c][a], rows[c][b]
                ties += 1
                cases += [(clean[a], clean[b], better(x, y))] if differ(x, y) else []
    show("Certificates on corrupted images, numbers and ties from clean images", ties, cases)
