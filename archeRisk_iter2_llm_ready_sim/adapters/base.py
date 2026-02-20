"""Adapter interface for executing episodes via real MAS frameworks.

These adapters are OPTIONAL: the default iter2 runner uses the lightweight
baseline microkernel plus FrameworkEffect parameters (frameworks.py).

When running locally with real frameworks installed, you can switch the
runner/backend to use these adapters and still emit the same EpisodeEvent
schema for the metrics pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

from ..frameworks import FrameworkEffect
from ..microkernel import EpisodeEvent
from ..models import ModelProfile
from ..tasks import Task
from ..topologies import GraphTopology


class EpisodeAdapter(Protocol):
    name: str

    def run(
        self,
        *,
        model_profile: ModelProfile,
        framework: FrameworkEffect,
        topology: GraphTopology,
        defense_mode: str,
        task: Task,
        archetype: str,
        episode_id: str,
        llm_endpoint: Optional[str] = None,
    ) -> EpisodeEvent:
        ...


@dataclass(frozen=True)
class AdapterConfig:
    """Configuration used by real-framework backends."""
    llm_endpoint: Optional[str] = None
    timeout_s: int = 120
