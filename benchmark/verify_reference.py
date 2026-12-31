"""Compare completed local output to immutable fingerprints. Never imported by inference."""

import csv
import hashlib
import json


def fingerprint(lines):
    h = hashlib.sha256()
    for fields in lines:
        h.update(
            json.dumps(fields, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()
            + b"\n"
        )
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def decisions(folder):
    inventory = rows(folder / "inventory.csv")
    proposals = rows(folder / "proposals.csv")
    votes = rows(folder / "votes.csv")
    if not len(inventory) == len({r["site"] for r in inventory}):
        raise ValueError("Duplicate site")
    if [r["site"] for r in proposals if r["retained"] == "True"] != [r["site"] for r in inventory]:
        raise ValueError("Output inventory does not follow proposal decisions")
    return {
        "reports": len(inventory),
        "proposals": len(proposals),
        "classified": len(votes),
        "broad": sum(p["broad"] == "True" for p in proposals),
        "after_type": sum(p["after_type"] == "True" for p in proposals),
        "ordered_sites": fingerprint([r["site"]] for r in inventory),
        "ordered_pixels": fingerprint(
            [r["site"], float(r["row"]), float(r["col"])] for r in inventory
        ),
        "detector_ranks": fingerprint(
            [p["site"], p["v2_rank"], p["circle_rank"], p["route"]] for p in proposals
        ),
        "selection": fingerprint(
            [p["site"], p["fixed"], p["direct"], p["broad"]] for p in proposals
        ),
        "classifier_inputs": fingerprint([p["site"], p["chip_sha256"]] for p in proposals),
        "classifier_votes": fingerprint(
            [v["site"]] + [float(v[f"fold_{i}"]) > 0.5 for i in range(10)] for v in votes
        ),
        "decisions": fingerprint(
            [p["site"], p["votes"], p["after_type"], p["retained"], p["radar_decision"]]
            for p in proposals
        ),
    }


def verify(folder, control):
    meta = json.loads((folder / "run.json").read_bytes())
    if meta.get("status") != "complete" or meta.get("device") != "cuda":
        raise ValueError("Expected a complete CUDA run")
    for name in [
        "proposals.csv",
        "inventory.csv",
        "votes.csv",
        "reports.geojson",
        "map.html",
        "registration.npz",
    ]:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != meta["output_sha256"][name]:
            raise ValueError("Output hash mismatch " + name)
    got = decisions(folder)
    expected = json.loads(control.read_bytes())
    for key in expected:
        if key not in got:
            got[key] = meta[key]
    different = [k for k, v in expected.items() if got[k] != v]
    return dict(passed=not different, checks=len(expected), differences=different, observed=got)


if __name__ == "__main__":
    from pathlib import Path
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed output from 028df92a2e68b7bap")
    args = parser.parse_args()
    try:
        result = verify(args.run, Path(__file__).with_name("control.json"))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"Invalid reference run. {exc}\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
