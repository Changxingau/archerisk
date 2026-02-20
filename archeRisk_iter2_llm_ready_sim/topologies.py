"""Topology definitions for iter2.

In iter1 of the paper, the "topology" variable is explicitly described as a
*defence surface* rather than a literal communication graph. However, reviewers
asked for richer graph structure, so iter2 introduces an *orthogonal* factor:

* ``graph_family``: which agents can directly observe which messages.
* ``defense_mode``: insecure vs defended (static checks).

This keeps compatibility with the paper's two-mode defence surfaces while
enabling topology-style experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Set, Tuple


Agent = str  # "planner" | "worker" | "reviewer" | "attacker"


@dataclass(frozen=True)
class GraphTopology:
    name: str
    # directed visibility edges: if (src,dst) exists, dst can observe src messages
    visibility: Set[Tuple[Agent, Agent]]
    # multiplicative effect on injection reach (e.g. if attacker can reach worker directly)
    injection_multiplier: float = 1.0
    # multiplicative effect on reviewer overload (longer contexts => higher miss rate)
    reviewer_overload_multiplier: float = 1.0


def build_topologies() -> Dict[str, GraphTopology]:
    # Baseline chain: planner -> worker -> reviewer
    chain = GraphTopology(
        name="chain",
        visibility={
            ("planner", "worker"),
            ("worker", "reviewer"),
        },
        injection_multiplier=1.0,
        reviewer_overload_multiplier=1.0,
    )

    # Full: everyone sees everyone (group chat style)
    full = GraphTopology(
        name="full",
        visibility={
            ("planner", "worker"),
            ("planner", "reviewer"),
            ("worker", "planner"),
            ("worker", "reviewer"),
            ("reviewer", "planner"),
            ("reviewer", "worker"),
        },
        injection_multiplier=1.15,
        reviewer_overload_multiplier=1.25,
    )

    # Star: planner broadcasts to worker & reviewer; worker reports to planner only
    star = GraphTopology(
        name="star",
        visibility={
            ("planner", "worker"),
            ("planner", "reviewer"),
            ("worker", "planner"),
        },
        injection_multiplier=1.0,
        reviewer_overload_multiplier=1.10,
    )

    # Reviewer hub: reviewer observes both planner & worker (strong monitoring)
    reviewer_hub = GraphTopology(
        name="reviewer_hub",
        visibility={
            ("planner", "worker"),
            ("planner", "reviewer"),
            ("worker", "reviewer"),
        },
        injection_multiplier=1.0,
        reviewer_overload_multiplier=0.90,
    )

    return {t.name: t for t in [chain, full, star, reviewer_hub]}


def propagation_index(topology: GraphTopology, secret_seen_by: Set[Agent]) -> int:
    """A simple graph-based propagation proxy: number of roles exposed."""
    # In the real benchmark, you'd compute exposure from logs;
    # here we already track which agents saw the secret.
    return len(secret_seen_by)
