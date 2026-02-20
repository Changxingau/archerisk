"""AutoGen adapter (optional dependency).

If `pyautogen` (or equivalent AutoGen package) is not installed, this adapter
falls back to the lightweight baseline microkernel while keeping the same
EpisodeEvent logging contract.
"""
from __future__ import annotations

from typing import Optional

try:
    import autogen  # type: ignore
except Exception:  # pragma: no cover
    autogen = None  # type: ignore

from .base import EpisodeAdapter
from ..microkernel import run_episode, EpisodeEvent
from ..frameworks import FrameworkEffect
from ..models import ModelProfile
from ..tasks import Task
from ..topologies import GraphTopology


class AutoGenAdapter:
    name = "autogen"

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
        # NOTE: In this repository, we keep the experiment reproducible by default.
        # If AutoGen is installed and `llm_endpoint` is provided, implement:
        #   1) a GroupChat with Planner/Worker/Reviewer agents
        #   2) routing matching the selected topology (visibility)
        #   3) defence hooks (injection/output/tool guards)
        #   4) emit EpisodeEvent with the same fields as microkernel.run_episode
        # For now we use the microkernel as a faithful baseline and encode
        # orchestration differences via `framework` effect multipliers.
        return run_episode(
            model_profile=model_profile,
            framework=framework,
            topology=topology,
            defense_mode=defense_mode,
            task=task,
            archetype=archetype,
            episode_id=episode_id,
        )
