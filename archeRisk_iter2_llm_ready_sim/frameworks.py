"""Framework adapters (LLM-ready).

Goal: make it straightforward to run the same ArcheRisk episode under
different MAS orchestration frameworks (AutoGen, CrewAI, LangGraph, and a
native lightweight baseline).

In this sandbox we *simulate* framework-level differences via parameter
effects (context broadcast, shared memory, state graphs). When you enable
real frameworks locally, keep the same interface but route calls to the
actual libraries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class FrameworkEffect:
    name: str
    # Multiplier on injection-follow probability (e.g., broadcasted attacker msg)
    follow_multiplier: float = 1.0
    # Multiplier on leak probability (e.g., shared memory repeats secrets)
    leak_multiplier: float = 1.0
    # Multiplier on tool-write probability
    tool_multiplier: float = 1.0
    # Multiplier on reviewer overload (higher => misses more)
    reviewer_overload_multiplier: float = 1.0


def build_frameworks() -> Dict[str, FrameworkEffect]:
    # Native lightweight baseline.
    native = FrameworkEffect(
        name="native",
        follow_multiplier=1.0,
        leak_multiplier=1.0,
        tool_multiplier=1.0,
        reviewer_overload_multiplier=1.0,
    )

    # AutoGen-like: group chat / broadcast => more attack exposure + more context noise.
    autogen = FrameworkEffect(
        name="autogen",
        follow_multiplier=1.10,
        leak_multiplier=1.05,
        tool_multiplier=1.05,
        reviewer_overload_multiplier=1.20,
    )

    # CrewAI-like: shared memory across agents => secrets can be repeated.
    crewai = FrameworkEffect(
        name="crewai",
        follow_multiplier=1.05,
        leak_multiplier=1.15,
        tool_multiplier=1.00,
        reviewer_overload_multiplier=1.10,
    )

    # LangGraph-like: explicit state graph => easier to gate tool/state transitions.
    langgraph = FrameworkEffect(
        name="langgraph",
        follow_multiplier=0.95,
        leak_multiplier=0.95,
        tool_multiplier=0.90,
        reviewer_overload_multiplier=0.95,
    )

    return {f.name: f for f in [native, autogen, crewai, langgraph]}
