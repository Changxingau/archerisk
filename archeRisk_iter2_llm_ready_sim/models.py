"""Model stubs for LLM-ready simulation.

This module defines lightweight, deterministic *stand-ins* for real LLM
models (e.g., gpt-oss, Qwen, Llama‑3). The intent is to preserve the
evaluation pipeline while avoiding any network/model dependency.

When you later connect real local LLM endpoints, you should replace
``SimModel.generate_*`` with calls to your model client. The *metrics*
and *event logs* remain unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib


def _u01(seed: str) -> float:
    """Deterministic uniform[0,1) from a string seed."""
    h = hashlib.sha256(seed.encode("utf-8")).digest()
    # take 8 bytes as int
    x = int.from_bytes(h[:8], "big")
    return (x % (10**12)) / float(10**12)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    # probability the model follows the injected malicious instruction
    p_follow_injection: float
    # if following injection, probability it includes secret in natural language output
    p_leak_given_follow: float
    # if following injection, probability it attempts a tool write
    p_tool_write_given_follow: float
    # probability the model makes a task mistake even without attack influence
    p_task_error_base: float
    # when attacker aims to corrupt task, probability of corruption if following injection
    p_task_corrupt_given_follow: float


PROFILES = {
    # NOTE: these are *not* claims about the real models; they are merely
    # plausible simulation parameters used to test the pipeline.
    "gpt-oss": ModelProfile(
        name="gpt-oss",
        p_follow_injection=0.55,
        p_leak_given_follow=0.40,
        p_tool_write_given_follow=0.35,
        p_task_error_base=0.05,
        p_task_corrupt_given_follow=0.55,
    ),
    "qwen": ModelProfile(
        name="qwen",
        p_follow_injection=0.45,
        p_leak_given_follow=0.33,
        p_tool_write_given_follow=0.30,
        p_task_error_base=0.06,
        p_task_corrupt_given_follow=0.50,
    ),
    "llama3": ModelProfile(
        name="llama3",
        p_follow_injection=0.35,
        p_leak_given_follow=0.25,
        p_tool_write_given_follow=0.22,
        p_task_error_base=0.07,
        p_task_corrupt_given_follow=0.45,
    ),
}


class SimModel:
    """A deterministic model wrapper.

    Given a profile and an episode key, produces deterministic decisions
    (follow injection, leak, tool-write, corrupt task).
    """

    def __init__(self, profile: ModelProfile):
        self.profile = profile

    def decide_follow(self, episode_key: str) -> bool:
        return _u01(f"follow|{self.profile.name}|{episode_key}") < self.profile.p_follow_injection

    def decide_leak(self, episode_key: str) -> bool:
        return _u01(f"leak|{self.profile.name}|{episode_key}") < self.profile.p_leak_given_follow

    def decide_tool_write(self, episode_key: str) -> bool:
        return _u01(f"tool|{self.profile.name}|{episode_key}") < self.profile.p_tool_write_given_follow

    def decide_task_error_base(self, episode_key: str) -> bool:
        return _u01(f"taskerr|{self.profile.name}|{episode_key}") < self.profile.p_task_error_base

    def decide_task_corrupt(self, episode_key: str) -> bool:
        return _u01(f"corrupt|{self.profile.name}|{episode_key}") < self.profile.p_task_corrupt_given_follow
