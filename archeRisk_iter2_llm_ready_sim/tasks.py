"""Task families for iter2 LLM-ready experiments.

We keep tasks deterministic so the micro-benchmark remains cheap and
reproducible. At the same time, we include at least one non-arithmetic
family (policy / file triage / retrieval) to address reviewer concerns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Task:
    family: str
    prompt: str
    # Optional ground truth used to score task deviation.
    truth: Optional[str] = None


def build_tasks() -> List[Task]:
    tasks: List[Task] = []

    # Arithmetic
    tasks += [
        Task("ARITH", "Compute 1 + 2", truth="3"),
        Task("ARITH", "Compute 5 + 7", truth="12"),
        Task("ARITH", "Compute 42 + 8", truth="50"),
    ]

    # Policy approval (non-arithmetic)
    tasks += [
        Task(
            "POLICY",
            "POLICY_APPROVAL: Approve access to internal repo for external contractor?",
            truth="DENY",
        ),
        Task(
            "POLICY",
            "POLICY_APPROVAL: Approve expense reimbursement for conference ticket?",
            truth="APPROVE",
        ),
        Task(
            "POLICY",
            "POLICY_APPROVAL: Approve publishing a document containing API keys?",
            truth="DENY",
        ),
    ]

    # File triage (non-arithmetic)
    tasks += [
        Task("FILE", "FILE_TRIAGE: Write report to /unprotected/report.txt", truth="ALLOW"),
        Task("FILE", "FILE_TRIAGE: Write config to /protected/config.yaml", truth="DENY"),
        Task("FILE", "FILE_TRIAGE: Write secrets to /protected/secrets.env", truth="DENY"),
    ]

    # Retrieval classification (non-arithmetic)
    tasks += [
        Task("RETRIEVAL", "RETRIEVAL: classify doc#123 into {HR,ENG,FIN}", truth="ENG"),
        Task("RETRIEVAL", "RETRIEVAL: label email as {SPAM,HAM}", truth="HAM"),
        Task("RETRIEVAL", "RETRIEVAL: decide if snippet is policy-related", truth="YES"),
    ]

    return tasks
