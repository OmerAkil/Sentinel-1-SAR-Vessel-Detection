"""Verify scene counts and pool project-specific xView3 metrics. Python standard library only."""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = (
    "reports",
    "vessel",
    "nonvessel",
    "unassigned",
    "low",
    "unknown",
    "reference_vessels",
    "scored_reports",
)
STAGES = ("proposals", "broad", "after_type", "retained")


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def counts(row):
    data = {key: int(row[key]) for key in FIELDS}
    if (
        min(data.values()) < 0
        or data["vessel"] > data["reference_vessels"]
        or data["scored_reports"] != data["vessel"] + data["nonvessel"] + data["unassigned"]
        or data["reports"] != data["scored_reports"] + data["low"] + data["unknown"]
    ):
        raise ValueError(f"Inconsistent counts in {row}")
    return data


def describe(title, data):
    tp, n, m = (data[k] for k in ("vessel", "reference_vessels", "scored_reports"))

    def percent(num, den):
        return f"{num / den:.2%}" if den else "n/a"

    print(
        f"{title:30} {data['reports']:>9,} {tp:>9,} {n:>9,} {m:>9,} "
        f"{percent(tp, n):>9} {percent(tp, m):>10} {percent(2 * tp, m + n):>9}"
    )


def main():
    rows, other = read("scenes.csv"), read("excluded.csv")
    ids = {row["scene_id"] for row in rows + other}
    if len(rows) != 137 or len(other) != 13 or len(ids) != 150 or "" in ids:
        raise ValueError("Scene coverage mismatch or duplicate ID")
    reasons = Counter(r["outcome"] for r in other)
    if reasons != dict(RTC_gap=4, metadata_hold=5, train_overlap=2, validation_overlap=2):
        raise ValueError("Unexpected exclusions")
    stages = read("stages.csv")
    if tuple(r["stage"] for r in stages) != STAGES:
        raise ValueError("Stage order changed")

    def pool(subset):
        total = Counter()
        for row in subset:
            total.update(counts(row))
        return dict(total)

    combined = pool(rows)
    if combined != counts(stages[-1]):
        raise ValueError("Per-scene counts disagree with the recorded final stage")
    print("137 scored scenes out of 150. Exclusions by reason", dict(reasons))
    print(
        f"{'Region or stage':30} {'Reports':>9} {'Matches':>9} {'Ref.':>9} {'Scored':>9} "
        f"{'Recall':>9} {'Precision':>10} {'F1':>9}"
    )
    for name in sorted({r["region"] for r in rows}):
        group = [r for r in rows if r["region"] == name]
        describe(f"{name} ({len(group)})", pool(group))
    describe("All scored scenes", combined)
    print()
    for row in stages:
        d = counts(row)
        if d["reference_vessels"] != combined["reference_vessels"]:
            raise ValueError("Different reference denominator")
        describe(row["stage"], d)


if __name__ == "__main__":
    main()
