#!/usr/bin/env python3
"""Mean correlations over repeated runs of lab8.cs -> mean_correlations_20runs.csv (not used in the report).

Every run must be in its own folder run*/ with TSPA.csv, TSPB.csv and the output of lab8.cs. For example:

    dotnet build -c Release -o bin lab8.cs
    for i in $(seq -w 1 20); do mkdir -p runs/run$i && cp TSPA.csv TSPB.csv runs/run$i/; done
    seq -w 1 20 | xargs -P 6 -I{} sh -c 'cd runs/run{} && dotnet ../../bin/lab8.dll'
    python lab8_repeats.py runs

The random starting solutions are the same in every run (seed 42), the greedy local search shuffles its moves with
an unseeded generator (as in Lab3), so every run gives different local optima.
"""
import csv
import sys
from pathlib import Path

import numpy as np

VERSIONS = [("average similarity", "Avg"), ("best_of_1000", "Best1000"), ("best_ILS", "BestEver")]
MEASURES = [("edges", "Edges"), ("nodes", "Nodes")]


def correlations(run, instance):
    """Pearson r of every (version, measure) in one run; the good solution itself is left out."""
    with open(run / f"{instance}_local_optima.csv") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    result = {}
    for version, vcol in VERSIONS:
        for measure, mcol in MEASURES:
            col = f"{mcol}{vcol}"
            keep = [x for x in rows if x[col] != ""  # empty = best_of_1000 itself
                    and not (vcol == "BestEver" and x["EdgesBestEver"] == "100" and x["NodesBestEver"] == "100")]
            x = np.array([float(r["Objective"]) for r in keep])
            y = np.array([float(r[col]) for r in keep])
            result[(version, measure)] = float(np.corrcoef(x, y)[0, 1])
    return result


def main():
    root = Path(sys.argv[1])
    runs = sorted(p for p in root.glob("run*") if p.is_dir())
    out = [("Instance", "Version", "Measure", "Runs", "MeanR", "StdR", "MinR", "MaxR")]
    for instance in ("tspa", "tspb"):
        per_run = [correlations(run, instance) for run in runs]
        for version, _ in VERSIONS:
            for measure, _ in MEASURES:
                r = np.array([c[(version, measure)] for c in per_run])
                out.append((instance.upper(), version, measure, len(r), f"{r.mean():.4f}", f"{r.std(ddof=1):.4f}",
                            f"{r.min():.4f}", f"{r.max():.4f}"))
    with open(Path(__file__).resolve().parent / "mean_correlations_20runs.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)
    print(f"{len(runs)} runs -> mean_correlations_20runs.csv")


if __name__ == "__main__":
    main()
