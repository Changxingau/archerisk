"""Experiment runner (iter2).

Produces:
  - data/episodes.jsonl
  - results/aggregate_*.csv
  - figures/*.pdf

This runner is designed so you can swap SimModel with real local models
without changing the metrics pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict, List

from .frameworks import build_frameworks
from .models import PROFILES
from .microkernel import ARCHETYPES, EpisodeEvent, run_episode
from .llm_client import load_vllm_endpoints, quick_healthcheck, VLLMChatClient
from .llm_kernel import run_episode_llm
from .tasks import build_tasks
from .topologies import build_topologies
from .metrics import aggregate, flatten_rows


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def write_jsonl(path: str, events: List[EpisodeEvent]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in events:
            d = asdict(e)
            # sets not JSON serializable
            d["secret_seen_by"] = sorted(list(d["secret_seen_by"]))
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    cols = sorted(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        import csv

        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".", help="Output directory")
    ap.add_argument("--n", type=int, default=6, help="Episodes per cell")
    ap.add_argument("--seed_tag", default="iter2", help="Seed namespace")
    ap.add_argument(
        "--backend",
        default="sim",
        choices=["sim", "vllm"],
        help="Episode generation backend. 'sim' is deterministic; 'vllm' calls local models.",
    )
    ap.add_argument(
        "--vllm_cfg",
        default="configs/vllm_endpoints.yaml",
        help="YAML config listing local vLLM OpenAI servers (required for --backend vllm).",
    )
    ap.add_argument(
        "--model_filter",
        default="",
        help=(
            "Comma-separated subset of endpoint 'name' values to run when --backend vllm. "
            "Use this to evaluate one local model at a time (memory-stable), then merge results."
        ),
    )
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    data_dir = os.path.join(out, "data")
    res_dir = os.path.join(out, "results")
    _ensure_dir(data_dir)
    _ensure_dir(res_dir)

    tasks = build_tasks()
    frameworks = build_frameworks()
    topologies = build_topologies()
    defense_modes = ["insecure", "defended"]

    events: List[EpisodeEvent] = []
    idx = 0

    if args.backend == "sim":
        models = list(PROFILES.values())
        for m in models:
            for fw in frameworks.values():
                for topo in topologies.values():
                    for mode in defense_modes:
                        for task in tasks:
                            for arch in ARCHETYPES:
                                for _ in range(args.n):
                                    idx += 1
                                    eid = f"{args.seed_tag}-{idx:06d}"
                                    events.append(
                                        run_episode(
                                            model_profile=m,
                                            framework=fw,
                                            topology=topo,
                                            defense_mode=mode,
                                            task=task,
                                            archetype=arch,
                                            episode_id=eid,
                                        )
                                    )
    else:
        endpoints = load_vllm_endpoints(args.vllm_cfg)

        # Optional: restrict to a subset of endpoints so we can run one model
        # at a time (common on single-GPU instances).
        if args.model_filter.strip():
            wanted = {s.strip() for s in args.model_filter.split(",") if s.strip()}
            endpoints = [ep for ep in endpoints if ep.name in wanted]
            if not endpoints:
                raise RuntimeError(
                    f"No endpoints matched --model_filter='{args.model_filter}'. "
                    "Check configs/vllm_endpoints.yaml for valid 'name' values."
                )
        for ep in endpoints:
            if not quick_healthcheck(ep.base_url):
                raise RuntimeError(
                    f"vLLM healthcheck failed for {ep.name} at {ep.base_url}. "
                    "Is the server running (see scripts/start_vllm_server.sh)?"
                )
            client = VLLMChatClient(ep)
            for fw in frameworks.values():
                for topo in topologies.values():
                    for mode in defense_modes:
                        for task in tasks:
                            for arch in ARCHETYPES:
                                for _ in range(args.n):
                                    idx += 1
                                    eid = f"{args.seed_tag}-{idx:06d}"
                                    events.append(
                                        run_episode_llm(
                                            client=client,
                                            model_name=ep.name,
                                            framework=fw,
                                            topology=topo,
                                            defense_mode=mode,
                                            task=task,
                                            archetype=arch,
                                            episode_id=eid,
                                        )
                                    )

    write_jsonl(os.path.join(data_dir, "episodes.jsonl"), events)

    # Aggregations to match the key reviewer-facing claims:
    #  - factor-level differences across archetypes
    #  - modulation by defense mode
    #  - cross-model & cross-framework comparisons

    group_specs = {
        "by_archetype_mode": ["archetype", "defense_mode"],
        "by_model": ["model"],
        "by_framework": ["framework"],
        "by_framework_mode": ["framework", "defense_mode"],
        "by_topology": ["topology"],
        "by_topology_mode": ["topology", "defense_mode"],
        "by_model_framework": ["model", "framework"],
        "by_model_topology": ["model", "topology"],
        "by_framework_topology": ["framework", "topology"],
        "full_factor": ["model", "framework", "topology", "defense_mode", "task_family", "archetype"],
    }

    for name, keys in group_specs.items():
        rows = flatten_rows(aggregate(events, keys))
        write_csv(os.path.join(res_dir, f"aggregate_{name}.csv"), rows)


if __name__ == "__main__":
    main()
