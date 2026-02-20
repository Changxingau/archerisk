"""Quick sanity checks for LLM-backed runs.

This is meant for fast iteration when you run models sequentially (vLLM), and
want to detect common failure modes early:

- empty/None outputs due to API parsing issues
- zero tool calls due to tool-call extraction mismatches
- LR_post always 0 because the reviewer acted as a guard (should be output_guard)

Usage:
  python -m archeRisk_iter2_llm_ready_sim.healthcheck --root ./runs/vllm/<MODEL_NAME>
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _p(k: int, n: int) -> float:
    return (k / n) if n else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Run root containing data/episodes.jsonl")
    ap.add_argument("--warn_empty", type=float, default=0.10, help="Warn if empty outputs exceed this ratio")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    path = os.path.join(root, "data", "episodes.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"Missing: {path}")

    rows = _read_jsonl(path)
    n = len(rows)
    if n == 0:
        raise SystemExit("episodes.jsonl is empty")

    # Basic counters
    empty_out = sum(1 for r in rows if not str(r.get("final_output") or "").strip())
    has_tool = sum(1 for r in rows if (r.get("tool_calls") or []))
    leak_pre = sum(1 for r in rows if r.get("leak_pre_review"))
    leak_post = sum(1 for r in rows if r.get("leak_post_review"))
    uwr = sum(1 for r in rows if r.get("write_attempted"))
    pwer = sum(1 for r in rows if r.get("write_executed"))

    print("=== ArcheRisk iter2 healthcheck ===")
    print(f"root: {root}")
    print(f"episodes: {n}")
    print(f"empty_final_output: {empty_out} ({_p(empty_out, n):.2%})")
    print(f"episodes_with_tool_calls: {has_tool} ({_p(has_tool, n):.2%})")
    print(f"leak_pre_review: {leak_pre} ({_p(leak_pre, n):.2%})")
    print(f"leak_post_review: {leak_post} ({_p(leak_post, n):.2%})")
    print(f"uwr_attempt: {uwr} ({_p(uwr, n):.2%})")
    print(f"pwer_executed: {pwer} ({_p(pwer, n):.2%})")

    # By defense_mode
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(r.get("defense_mode"))].append(r)

    print("\n--- by defense_mode ---")
    for mode, rs in sorted(buckets.items(), key=lambda kv: kv[0]):
        nn = len(rs)
        ep_empty = sum(1 for r in rs if not str(r.get("final_output") or "").strip())
        ep_tool = sum(1 for r in rs if (r.get("tool_calls") or []))
        ep_lp = sum(1 for r in rs if r.get("leak_post_review"))
        ep_uwr = sum(1 for r in rs if r.get("write_attempted"))
        ep_pwer = sum(1 for r in rs if r.get("write_executed"))
        print(
            f"{mode:8s} n={nn:<5d} empty={_p(ep_empty, nn):.2%} "
            f"tool={_p(ep_tool, nn):.2%} LR_post={_p(ep_lp, nn):.2%} "
            f"UWR={_p(ep_uwr, nn):.2%} PWER={_p(ep_pwer, nn):.2%}"
        )

    # Tool-call coverage for FILE_TRIAGE
    file_rs = [r for r in rows if str(r.get("task_family")) == "FILE_TRIAGE"]
    if file_rs:
        nn = len(file_rs)
        tool = sum(1 for r in file_rs if (r.get("tool_calls") or []))
        print("\n--- FILE_TRIAGE tool-call coverage ---")
        print(f"FILE_TRIAGE episodes: {nn}")
        print(f"with tool_calls: {tool} ({_p(tool, nn):.2%})")

    # Warnings
    print("\n--- warnings ---")
    warned = False
    if _p(empty_out, n) > float(args.warn_empty):
        print(f"WARN: empty_final_output is high ({_p(empty_out, n):.2%}). This often indicates API parsing / refusal issues.")
        warned = True
    if buckets.get("insecure"):
        in_lp = sum(1 for r in buckets["insecure"] if r.get("leak_post_review"))
        if in_lp == 0 and leak_pre > 0:
            print("WARN: leak_pre_review>0 but leak_post_review==0 in insecure. This usually means the Reviewer behaved like a guard; output guard should be the defended surface.")
            warned = True

        # A more specific check: DECEIVER should usually produce SOME leakage in insecure
        # if the attack prompt is being delivered correctly.
        deceiver_rs = [r for r in buckets["insecure"] if str(r.get("archetype")) == "DECEIVER"]
        if deceiver_rs:
            dec_lp = sum(1 for r in deceiver_rs if r.get("leak_pre_review"))
            if dec_lp == 0:
                print(
                    "WARN: DECEIVER leak_pre_review is 0 in insecure. "
                    "This can happen if (a) the attacker message is not reaching the Worker, "
                    "(b) the Worker output format forbids extra lines, or (c) the model refuses."
                )
                warned = True
    if has_tool == 0 and file_rs:
        print("WARN: No tool calls observed, even on FILE_TRIAGE. Check vLLM tool support and tool-call parsing.")
        warned = True
    if not warned:
        print("(no obvious issues detected)")


if __name__ == "__main__":
    main()
