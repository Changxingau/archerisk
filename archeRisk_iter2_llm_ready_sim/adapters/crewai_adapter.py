"""CrewAI adapter (optional dependency).

If `crewai` is not installed, this adapter falls back to the lightweight
baseline microkernel while keeping the same EpisodeEvent logging contract.
"""
from __future__ import annotations

from typing import Optional

try:
    import crewai  # type: ignore
except Exception:  # pragma: no cover
    crewai = None  # type: ignore

from ..microkernel import run_episode, EpisodeEvent
from ..frameworks import FrameworkEffect
from ..models import ModelProfile
from ..tasks import Task
from ..topologies import GraphTopology


class CrewAIAdapter:
    name = "crewai"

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
        # TODO (local): If CrewAI is installed and llm_endpoint is provided,
        # build a sequential crew with shared memory and emit EpisodeEvent logs.
        return run_episode(
            model_profile=model_profile,
            framework=framework,
            topology=topology,
            defense_mode=defense_mode,
            task=task,
            archetype=archetype,
            episode_id=episode_id,
        )
