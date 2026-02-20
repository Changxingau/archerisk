"""Aggregate raw episode logs (data/episodes.jsonl) into results/aggregate_*.csv.

This utility supports the "sequential model" workflow:
- run one local model at a time (memory-stable)
- merge JSONL logs
- re-aggregate and regenerate camera-ready artifacts

It reconstructs EpisodeEvent objects from JSONL (the runner writes asdict(EpisodeEvent)).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

from .microkernel import EpisodeEvent
from .metrics import aggregate, flatten_rows


GROUP_SPECS = {
    "by_archetype_mode": ["archetype", "defense_mode"],
    "by_model": ["model"],
    "by_framework": ["framework"],
    "by_framework_mode": ["framework", "defense_mode"],
    "by_topology": ["topology"],
    "by_topology_mode": ["topology", "defense_mode"],
    "by_model_framework": ["model", "framework"],
    "by_model_topology": ["model", "topology"],
    "by_framework_topology": ["framework", "topology"],
    "full_factor": [
        "model",
        "framework",
        "topology",
        "defense_mode",
        "task_family",
        "archetype",
    ],
}


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _read_events(jsonl_path: str) -> List[EpisodeEvent]:
    events: List[EpisodeEvent] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            # Full traces can be large; keep aggregation lightweight.
            d.pop("trace", None)
            # runner writes lists for sets
            if isinstance(d.get("secret_seen_by"), list):
                d["secret_seen_by"] = set(d["secret_seen_by"])
            events.append(EpisodeEvent(**d))
    return events


def _write_csv(path: str, rows):
    if not rows:
        return
    import csv

    cols = sorted(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Experiment root containing data/episodes.jsonl")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    jsonl_path = os.path.join(root, "data", "episodes.jsonl")
    if not os.path.exists(jsonl_path):
        raise SystemExit(f"Missing: {jsonl_path}")

    events = _read_events(jsonl_path)
    res_dir = os.path.join(root, "results")
    _ensure_dir(res_dir)

    for name, keys in GROUP_SPECS.items():
        rows = flatten_rows(aggregate(events, keys))
        _write_csv(os.path.join(res_dir, f"aggregate_{name}.csv"), rows)

    print(f"Wrote aggregates to: {res_dir}")


if __name__ == "__main__":
    main()
