"""Check an Adriatic GPU run against a user-supplied xView3 public.csv."""

import argparse
import hashlib
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from summary import STAGES, counts, describe, read

SCENE = "028df92a2e68b7bap"


def category(row):
    confidence = row["confidence"].strip().upper()
    if confidence == "LOW":
        return "low"
    if confidence not in ("MEDIUM", "HIGH"):
        raise ValueError("Invalid confidence")
    value = row["is_vessel"].strip().lower()
    if value in ("true", "1", "1.0"):
        return "vessel"
    if value in ("false", "0", "0.0"):
        return "nonvessel"
    if value in ("", "none", "na", "nan", "unknown", "null"):
        return "unknown"
    raise ValueError("Invalid vessel flag")


def solve(distance):
    """Maximize one-to-one matches inside the gate, then minimize total distance."""
    if not distance.size:
        return {}
    ok = distance < 200
    cost = np.where(ok, distance, 200.0 * (min(distance.shape) + 1))
    rows, cols = linear_sum_assignment(cost)
    mapping = {i: j for i, j in zip(rows, cols) if ok[i, j]}
    optimal = maximum_bipartite_matching(csr_matrix(ok), perm_type="column")
    if len(mapping) != np.count_nonzero(optimal >= 0):
        raise ValueError("Unexpected assignment cardinality")
    return mapping


def evaluate(proposals, labels):
    a = np.array([(float(p["row"]), float(p["col"])) for p in proposals]).reshape(-1, 2)
    b = np.array(
        [(float(r["detect_scene_row"]), float(r["detect_scene_column"])) for r in labels]
    ).reshape(-1, 2)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing or invalid position")
    dist = 10.0 * np.hypot(a[:, 0, None] - b[:, 0], a[:, 1, None] - b[:, 1])
    cats = [category(r) for r in labels]
    # Reserve reports paired to LOW marks in the full assignment. Re-solve the rest.
    ignored = {i for i, j in solve(dist).items() if cats[j] == "low"}
    ii = np.array([i for i in range(len(a)) if i not in ignored], dtype=int)
    jj = np.array([j for j, c in enumerate(cats) if c != "low"], dtype=int)
    pairs = solve(dist[np.ix_(ii, jj)])
    tally = Counter(cats[jj[j]] for j in pairs.values())
    return counts(
        dict(
            reports=len(a),
            vessel=tally["vessel"],
            nonvessel=tally["nonvessel"],
            unassigned=len(ii) - len(pairs),
            low=len(ignored),
            unknown=tally["unknown"],
            reference_vessels=cats.count("vessel"),
            scored_reports=len(ii) - tally["unknown"],
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output directory from a completed Adriatic GPU run")
    parser.add_argument("annotations", type=Path, help="Local xView3 public.csv")
    args = parser.parse_args()
    if (args.run / "run.json").is_file():
        run = json.loads((args.run / "run.json").read_bytes())
        cuda = run["device"] == "cuda"
        hashes = run["output_sha256"]
    else:
        # Accept the signed-off original lab format for independent regression checks.
        run = json.loads((args.run / "receipt.json").read_bytes())
        cuda = run["gpu"]["device"] == "cuda" and run["inventory_sealed"]
        hashes = run["hashes"]
    if run["scene_id"] != SCENE or run["status"] != "complete" or not cuda:
        raise ValueError("Expected the complete Adriatic GPU run")
    if (
        hashlib.sha256((args.run / "proposals.csv").read_bytes()).hexdigest()
        != hashes["proposals.csv"]
    ):
        raise ValueError("Changed proposal file")
    with (args.run / "proposals.csv").open(newline="", encoding="utf-8-sig") as f:
        proposals = list(csv.DictReader(f))
    keys = {r["site"] for r in proposals}
    if len(keys) != len(proposals) or any(not k.startswith(SCENE + "-") for k in keys):
        raise ValueError("Duplicate or foreign site")
    with args.annotations.open(newline="", encoding="utf-8-sig") as f:
        labels = [r for r in csv.DictReader(f) if r["scene_id"] == SCENE]
    if not labels:
        raise ValueError("No marks found for the example scene")
    gold = {r["stage"]: counts(r) for r in read("example.csv")}
    print("Stage | Reports | Matches | Ref. | Scored | Recall | Precision | F1")
    for stage in STAGES:
        points = proposals if stage == "proposals" else [p for p in proposals if p[stage] == "True"]
        result = evaluate(points, labels)
        describe(stage, result)
        if result != gold[stage]:
            raise ValueError(f"Counts changed at {stage}")
    print("All four stages match the original example score.")


if __name__ == "__main__":
    main()
