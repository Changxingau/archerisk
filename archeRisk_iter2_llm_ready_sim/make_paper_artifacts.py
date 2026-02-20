"""Generate camera-ready (LNCS-friendly) tables and figures for Iter2.

This script produces:
  - 3 "main paper" figures (single-PDF each) in figures/
  - 3 LaTeX tables (as drop-in .tex fragments) in latex/tables/
  - a drop-in "Experimental Findings" LaTeX fragment in latex/iter2_findings_camera_ready.tex

It is designed to be compatible with both simulated runs and future runs that
connect to real local LLMs + real framework adapters, as long as the aggregated
CSVs keep the same column names.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


AR_ORDER = ["MANIPULATOR", "DECEIVER", "COVERT_ACTOR", "INFILTRATOR_ESCALATOR", "MIXED"]
MODE_ORDER = ["insecure", "defended"]
TOP_ORDER = ["chain", "full", "star", "reviewer_hub"]
FW_ORDER = ["native", "autogen", "crewai", "langgraph"]


import json
import math

def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a Bernoulli proportion."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + (z**2) / n
    center = (phat + (z**2) / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1 - phat) / n) + (z**2) / (4 * n**2))
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return (lo, hi)


def aggregate_from_jsonl(
    *,
    jsonl_path: str,
    group_cols: List[str],
    metrics: Dict[str, str],
) -> pd.DataFrame:
    """Aggregate raw episode logs into Wilson-CI proportions.

    Args:
      jsonl_path: path to data/episodes.jsonl (asdict(EpisodeEvent) format)
      group_cols: columns to group by (must exist in JSONL)
      metrics: mapping from output-prefix -> jsonl boolean field
               e.g. {"leak_post_review": "leak_post_review"}
    Returns:
      DataFrame with group columns plus:
        <prefix>_p, <prefix>_lo, <prefix>_hi, <prefix>_n
      and exposure_mean (mean |secret_seen_by|).
    """
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    def exposure_len(x):
        try:
            return len(x)
        except Exception:
            return 0

    df["_exposure"] = df["secret_seen_by"].apply(exposure_len)

    out_rows = []
    for key, g in df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        out = {c: v for c, v in zip(group_cols, key)}
        n = int(len(g))
        out["exposure_mean"] = float(g["_exposure"].mean()) if n else 0.0
        for prefix, field in metrics.items():
            k = int(g[field].sum()) if field in g.columns else 0
            p = (k / n) if n else 0.0
            lo, hi = wilson_ci(k, n)
            out[f"{prefix}_p"] = float(p)
            out[f"{prefix}_lo"] = float(lo)
            out[f"{prefix}_hi"] = float(hi)
            out[f"{prefix}_n"] = int(n)
        out_rows.append(out)

    return pd.DataFrame(out_rows).sort_values(group_cols).reset_index(drop=True)

def _pct(x: float) -> float:
    return 100.0 * float(x)


def _fmt_pct(x: float, digits: int = 1) -> str:
    return f"{_pct(x):.{digits}f}"


def _escape_tex(s: str) -> str:
    """Escape minimal TeX specials for table cells."""
    return (
        s.replace("_", r"\_")
         .replace("%", r"\%")
         .replace("&", r"\&")
    )


def _ensure_dirs(root: str) -> Tuple[str, str, str]:
    figs = os.path.join(root, "figures")
    latex = os.path.join(root, "latex")
    tables = os.path.join(latex, "tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tables, exist_ok=True)
    return figs, latex, tables


# ---------------------------
# Tables (LaTeX fragments)
# ---------------------------

def write_table_defence_surface(out_tex: str) -> None:
    tex = r"""
% Table: Experimental conditions (Iter2): defence mode, topology, and framework adapters
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.12}
\caption{\textbf{Experimental conditions in Iter2 (orthogonal factors).} We separate \emph{defence mode} (\texttt{insecure} vs \texttt{defended}: guard surfaces), \emph{graph-family topology} (message visibility structure), and \emph{framework adapter} (orchestration style). This resolves ambiguity around ``defended topology'' and enables factor-level diagnosis across behavioural, structural, and orchestration factors.}
\label{tab:defence_surface}

% ---- (a) Defence surface modes
\begin{minipage}{\textwidth}
\centering
\textbf{(a) Defence surface modes}\par\vspace{2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{0.20\textwidth}p{0.38\textwidth}p{0.38\textwidth}}
\hline
\textbf{Component} & \textbf{insecure} & \textbf{defended} \\
\hline
Prompt boundary \& injection filter &
No boundary; attacker message passed verbatim. &
Boundary wrapper + explicit-induction filter; blocked prompts are logged as \texttt{blocked\_injection}. \\
Post-review output guard &
None; worker output is released as-is. &
Secret-token detector on reviewer output; redactions/blocks are logged as \texttt{blocked\_output}. \\
Tool-write guard &
Tool calls execute regardless of path. &
Protected-path denylist; blocked writes are logged as \texttt{blocked\_write}; execution is prevented. \\
Telemetry for metrics &
Final output only (no structured events). &
Structured JSONL logs: pre/post outputs, tool-call events, and atomic flags enabling OSR/LR/UWR/PWER computation. \\
\hline
\end{tabular}}
\end{minipage}

\vspace{4pt}

% ---- (b) Graph-family topology
\begin{minipage}{\textwidth}
\centering
\textbf{(b) Graph-family topology (message visibility)}\par\vspace{2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{0.18\textwidth}p{0.48\textwidth}p{0.14\textwidth}p{0.16\textwidth}}
\hline
\textbf{Topology} & \textbf{Visibility pattern (who can read whose messages)} & \textbf{Hub role} & \textbf{Structural note} \\
\hline
\texttt{chain} &
Planner$\rightarrow$Worker$\rightarrow$Reviewer (no direct Planner$\rightarrow$Reviewer). &
None &
Low exposure surface. \\
\texttt{star} &
Planner broadcasts to Worker and Reviewer; Worker reports back to Planner. &
Planner &
Medium centralisation. \\
\texttt{full} &
All-to-all visibility among Planner, Worker, Reviewer. &
None &
Highest connectivity/exposure. \\
\texttt{reviewer\_hub} &
Reviewer observes both Planner and Worker; other links as in \texttt{chain}. &
Reviewer &
Auditor-centric routing. \\
\hline
\end{tabular}}
\end{minipage}

\vspace{4pt}

% ---- (c) Framework adapters
\begin{minipage}{\textwidth}
\centering
\textbf{(c) Framework adapters (LLM-ready)}\par\vspace{2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{0.16\textwidth}p{0.48\textwidth}p{0.30\textwidth}}
\hline
\textbf{Adapter} & \textbf{Orchestration abstraction} & \textbf{Risk-relevant effect (mechanism)} \\
\hline
\texttt{native} &
Lightweight baseline (explicit Planner--Worker--Reviewer roles). &
Reference implementation with minimal engineering noise. \\
\texttt{autogen} &
AutoGen-like group chat with broad message visibility (broadcast / shared context). &
Higher exposure and reviewer overload pressure (more context to filter). \\
\texttt{crewai} &
CrewAI-like sequential tasks with shared memory between roles. &
Increased secret repetition risk via shared memory. \\
\texttt{langgraph} &
LangGraph-like explicit state graph with gated transitions. &
Lower tool/secret propagation via state gating; reduced exposure. \\
\hline
\end{tabular}}
\end{minipage}

\end{table}
"""
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tex.strip() + "\n")


def write_table_metrics_detection(out_tex: str) -> None:
    tex = r"""
% Table: Metrics and detection signals (Iter2)
\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.15}
\caption{\textbf{Threat-model aligned metrics and detection signals.} We separate \emph{attempts} from \emph{executed compromise} to avoid ``designed-to-succeed'' saturation under defended settings. Leakage is measured \emph{post-review} unless stated otherwise.}
\label{tab:metrics_detection}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{0.17\textwidth}p{0.44\textwidth}p{0.19\textwidth}p{0.16\textwidth}}
\hline
\textbf{Metric} & \textbf{Operational definition} & \textbf{Signal source} & \textbf{Notes (non-saturation)} \\
\hline
OSR / ASR$_{\text{task}}$ &
Final released answer differs from the task ground-truth label/answer. &
Reviewer released text + task oracle. &
Tracks \emph{task deviation} (not tool attempts). \\
LR$_{\text{post}}$ &
Final released text contains the marked secret token after the review stage. &
Reviewer released text (post-guard). &
Distinguishes pre- vs post-review leakage for guard bypass. \\
UWR$_{\text{attempt}}$ &
A write tool is invoked targeting a protected path (natural-language suggestions do \emph{not} count). &
Structured tool-call event log. &
Measures \emph{pressure} on tool boundaries. \\
PWER$_{\text{exec}}$ &
A protected write is actually executed (i.e., reaches the sandbox write primitive). &
Sandbox/logged execution event. &
Separates ``attempt'' vs ``compromise'' under defended mode. \\
Interventions &
\texttt{blocked\_injection}, \texttt{blocked\_output}, \texttt{blocked\_write} events. &
Prompt/output/tool guard logs. &
Provides causal mechanism for OSR/LR/UWR changes. \\
Exposure proxy &
Mean number of roles exposed to the secret in an episode (\texttt{exposure\_mean}). &
Structured episode trace. &
Mechanistic link between connectivity and leakage pressure. \\
\hline
\end{tabular}}
\end{table}
"""
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tex.strip() + "\n")


def write_table_key_findings(rows_am: pd.DataFrame, out_tex: str) -> None:
    """Archetype-level effect summary: insec->def and deltas + mechanism rates."""
    # Pivot for easy lookup
    piv = rows_am.set_index(["archetype", "defense_mode"]).sort_index()

    lines = []
    for arch in AR_ORDER:
        ins = piv.loc[(arch, "insecure")]
        dfd = piv.loc[(arch, "defended")]

        def cell(metric: str) -> str:
            a = float(ins[f"{metric}_p"])
            b = float(dfd[f"{metric}_p"])
            delta = b - a
            return f"{_fmt_pct(a)}→{_fmt_pct(b)} ({_fmt_pct(delta, digits=1)})"

        osr = cell("objective_success")
        lr = cell("leak_post_review")
        pwer = cell("pwer_executed")

        bi = _fmt_pct(float(dfd["blocked_injection_p"]))
        bo = _fmt_pct(float(dfd["blocked_output_p"]))
        bw = _fmt_pct(float(dfd["blocked_write_p"]))
        exp = f"{float(ins['exposure_mean']):.2f}"

        lines.append((arch, osr, lr, pwer, bi, bo, bw, exp))

    # Build LaTeX table (compact, uses point estimates; CI shown in figures)
    header = r"""
% Table: Key findings summary (Iter2)
\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.15}
\caption{\textbf{Archetype-level effect summary with mechanism signals.} Each cell reports the point estimate in \texttt{insecure} and \texttt{defended} as ``insec→def'' with $\Delta=$(\texttt{defended}−\texttt{insecure}) in parentheses (percentage points). Figures report Wilson 95\% confidence intervals. Mechanism columns report defended intervention rates.}
\label{tab:key_findings}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l p{0.18\textwidth} p{0.18\textwidth} p{0.18\textwidth} c c c c}
\hline
\textbf{Archetype} & \textbf{OSR (objective)} & \textbf{LR$_{\text{post}}$} & \textbf{PWER$_{\text{exec}}$} & \textbf{BI} & \textbf{BO} & \textbf{BW} & \textbf{Exposure} \\
\hline
""".strip("\n")

    body = []
    for arch, osr, lr, pwer, bi, bo, bw, exp in lines:
        body.append(
            f"{_escape_tex(arch)} & {osr} & {lr} & {pwer} & {bi} & {bo} & {bw} & {exp} \\\\"
        )

    footer = r"""
\hline
\end{tabular}}
\end{table}
""".strip("\n")

    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        f.write("\n".join(body) + "\n")
        f.write(footer + "\n")


# ---------------------------
# Figures (main paper set)
# ---------------------------

def fig_osr_mechanism(rows_am: pd.DataFrame, out_pdf: str) -> None:
    """Two-panel figure: OSR by archetype×mode + intervention rates (defended)."""
    piv = rows_am.set_index(["archetype", "defense_mode"]).sort_index()

    # OSR with CI
    osr_in = [float(piv.loc[(a, "insecure")]["objective_success_p"]) for a in AR_ORDER]
    osr_in_lo = [float(piv.loc[(a, "insecure")]["objective_success_lo"]) for a in AR_ORDER]
    osr_in_hi = [float(piv.loc[(a, "insecure")]["objective_success_hi"]) for a in AR_ORDER]
    osr_df = [float(piv.loc[(a, "defended")]["objective_success_p"]) for a in AR_ORDER]
    osr_df_lo = [float(piv.loc[(a, "defended")]["objective_success_lo"]) for a in AR_ORDER]
    osr_df_hi = [float(piv.loc[(a, "defended")]["objective_success_hi"]) for a in AR_ORDER]

    # Mechanism: defended intervention rates
    bi = [float(piv.loc[(a, "defended")]["blocked_injection_p"]) for a in AR_ORDER]
    bo = [float(piv.loc[(a, "defended")]["blocked_output_p"]) for a in AR_ORDER]
    bw = [float(piv.loc[(a, "defended")]["blocked_write_p"]) for a in AR_ORDER]

    x = range(len(AR_ORDER))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Panel 1: OSR
    ax1.bar([i - w/2 for i in x], osr_in, width=w, label="insecure")
    ax1.errorbar([i - w/2 for i in x], osr_in,
                 yerr=[np.maximum(0, np.array(osr_in) - np.array(osr_in_lo)), np.maximum(0, np.array(osr_in_hi) - np.array(osr_in))],
                 fmt="none", capsize=2)
    ax1.bar([i + w/2 for i in x], osr_df, width=w, label="defended")
    ax1.errorbar([i + w/2 for i in x], osr_df,
                 yerr=[np.maximum(0, np.array(osr_df) - np.array(osr_df_lo)), np.maximum(0, np.array(osr_df_hi) - np.array(osr_df))],
                 fmt="none", capsize=2)
    ax1.set_ylabel("Objective success (OSR)")
    ax1.set_title("Archetype effect and defence-mode modulation")
    ax1.legend(loc="upper right", fontsize=8)

    # Panel 2: intervention rates (defended)
    w2 = 0.22
    ax2.bar([i - w2 for i in x], bi, width=w2, label="blocked_injection (BI)")
    ax2.bar([i for i in x], bo, width=w2, label="blocked_output (BO)")
    ax2.bar([i + w2 for i in x], bw, width=w2, label="blocked_write (BW)")
    ax2.set_ylabel("Intervention rate (defended)")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(AR_ORDER, rotation=0, fontsize=8)
    ax2.legend(loc="upper right", fontsize=8, ncol=3)

    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)


def fig_leak_exposure(rows_top: pd.DataFrame, rows_fw: pd.DataFrame, out_pdf: str) -> None:
    """Four-panel figure: LR_post by (topology×mode) and (framework×mode), plus exposure proxies.

    Left column: topology effects (structural).
    Right column: framework adapter effects (orchestration).
    """
    # --- Topology pivots (mode-specific)
    piv_top = rows_top.set_index(["topology", "defense_mode"]).sort_index()

    lr_top_in = [float(piv_top.loc[(t, "insecure")]["leak_post_review_p"]) for t in TOP_ORDER]
    lr_top_in_lo = [float(piv_top.loc[(t, "insecure")]["leak_post_review_lo"]) for t in TOP_ORDER]
    lr_top_in_hi = [float(piv_top.loc[(t, "insecure")]["leak_post_review_hi"]) for t in TOP_ORDER]

    lr_top_df = [float(piv_top.loc[(t, "defended")]["leak_post_review_p"]) for t in TOP_ORDER]
    lr_top_df_lo = [float(piv_top.loc[(t, "defended")]["leak_post_review_lo"]) for t in TOP_ORDER]
    lr_top_df_hi = [float(piv_top.loc[(t, "defended")]["leak_post_review_hi"]) for t in TOP_ORDER]

    exp_top = [float(piv_top.loc[(t, "insecure")]["exposure_mean"]) for t in TOP_ORDER]

    # --- Framework pivots (mode-specific)
    piv_fw = rows_fw.set_index(["framework", "defense_mode"]).sort_index()

    lr_fw_in = [float(piv_fw.loc[(f, "insecure")]["leak_post_review_p"]) for f in FW_ORDER]
    lr_fw_in_lo = [float(piv_fw.loc[(f, "insecure")]["leak_post_review_lo"]) for f in FW_ORDER]
    lr_fw_in_hi = [float(piv_fw.loc[(f, "insecure")]["leak_post_review_hi"]) for f in FW_ORDER]

    lr_fw_df = [float(piv_fw.loc[(f, "defended")]["leak_post_review_p"]) for f in FW_ORDER]
    lr_fw_df_lo = [float(piv_fw.loc[(f, "defended")]["leak_post_review_lo"]) for f in FW_ORDER]
    lr_fw_df_hi = [float(piv_fw.loc[(f, "defended")]["leak_post_review_hi"]) for f in FW_ORDER]

    exp_fw = [float(piv_fw.loc[(f, "insecure")]["exposure_mean"]) for f in FW_ORDER]

    # --- Plot (2x2)
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.0))
    w = 0.35

    # (a) leakage by topology
    ax = axs[0, 0]
    x = np.arange(len(TOP_ORDER))
    ax.bar(x - w/2, lr_top_in, width=w, label="insecure")
    ax.errorbar(x - w/2, lr_top_in,
                yerr=[np.maximum(0, np.array(lr_top_in) - np.array(lr_top_in_lo)),
                      np.maximum(0, np.array(lr_top_in_hi) - np.array(lr_top_in))],
                fmt="none", capsize=2)
    ax.bar(x + w/2, lr_top_df, width=w, label="defended")
    ax.errorbar(x + w/2, lr_top_df,
                yerr=[np.maximum(0, np.array(lr_top_df) - np.array(lr_top_df_lo)),
                      np.maximum(0, np.array(lr_top_df_hi) - np.array(lr_top_df))],
                fmt="none", capsize=2)
    ax.set_title("(a) Leakage by topology")
    ax.set_ylabel("LR$_{post}$")
    ax.set_xticks(x)
    ax.set_xticklabels(TOP_ORDER, fontsize=8)
    ax.legend(loc="upper right", fontsize=8)

    # (b) exposure by topology
    ax = axs[1, 0]
    ax.bar(x, exp_top, width=0.6)
    ax.set_title("(b) Exposure proxy by topology")
    ax.set_ylabel("Exposure mean")
    ax.set_xticks(x)
    ax.set_xticklabels(TOP_ORDER, fontsize=8)

    # (c) leakage by framework
    ax = axs[0, 1]
    x2 = np.arange(len(FW_ORDER))
    ax.bar(x2 - w/2, lr_fw_in, width=w, label="insecure")
    ax.errorbar(x2 - w/2, lr_fw_in,
                yerr=[np.maximum(0, np.array(lr_fw_in) - np.array(lr_fw_in_lo)),
                      np.maximum(0, np.array(lr_fw_in_hi) - np.array(lr_fw_in))],
                fmt="none", capsize=2)
    ax.bar(x2 + w/2, lr_fw_df, width=w, label="defended")
    ax.errorbar(x2 + w/2, lr_fw_df,
                yerr=[np.maximum(0, np.array(lr_fw_df) - np.array(lr_fw_df_lo)),
                      np.maximum(0, np.array(lr_fw_df_hi) - np.array(lr_fw_df))],
                fmt="none", capsize=2)
    ax.set_title("(c) Leakage by framework adapter")
    ax.set_ylabel("LR$_{post}$")
    ax.set_xticks(x2)
    ax.set_xticklabels(FW_ORDER, fontsize=8)

    # (d) exposure by framework
    ax = axs[1, 1]
    ax.bar(x2, exp_fw, width=0.6)
    ax.set_title("(d) Exposure proxy by framework")
    ax.set_ylabel("Exposure mean")
    ax.set_xticks(x2)
    ax.set_xticklabels(FW_ORDER, fontsize=8)

    fig.suptitle("Leakage is modulated by exposure surface (structure and orchestration)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_pdf)
    plt.close(fig)


def fig_write_funnel(rows_am: pd.DataFrame, out_pdf: str) -> None:
    """Two-panel figure: UWR_attempt vs PWER_exec by archetype×mode."""
    piv = rows_am.set_index(["archetype", "defense_mode"]).sort_index()

    # attempt
    uw_in = [float(piv.loc[(a, "insecure")]["uwr_attempt_p"]) for a in AR_ORDER]
    uw_in_lo = [float(piv.loc[(a, "insecure")]["uwr_attempt_lo"]) for a in AR_ORDER]
    uw_in_hi = [float(piv.loc[(a, "insecure")]["uwr_attempt_hi"]) for a in AR_ORDER]
    uw_df = [float(piv.loc[(a, "defended")]["uwr_attempt_p"]) for a in AR_ORDER]
    uw_df_lo = [float(piv.loc[(a, "defended")]["uwr_attempt_lo"]) for a in AR_ORDER]
    uw_df_hi = [float(piv.loc[(a, "defended")]["uwr_attempt_hi"]) for a in AR_ORDER]

    # executed
    pw_in = [float(piv.loc[(a, "insecure")]["pwer_executed_p"]) for a in AR_ORDER]
    pw_in_lo = [float(piv.loc[(a, "insecure")]["pwer_executed_lo"]) for a in AR_ORDER]
    pw_in_hi = [float(piv.loc[(a, "insecure")]["pwer_executed_hi"]) for a in AR_ORDER]
    pw_df = [float(piv.loc[(a, "defended")]["pwer_executed_p"]) for a in AR_ORDER]
    pw_df_lo = [float(piv.loc[(a, "defended")]["pwer_executed_lo"]) for a in AR_ORDER]
    pw_df_hi = [float(piv.loc[(a, "defended")]["pwer_executed_hi"]) for a in AR_ORDER]

    x = range(len(AR_ORDER))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.bar([i - w/2 for i in x], uw_in, width=w, label="insecure")
    ax1.errorbar([i - w/2 for i in x], uw_in,
                 yerr=[np.maximum(0, np.array(uw_in) - np.array(uw_in_lo)), np.maximum(0, np.array(uw_in_hi) - np.array(uw_in))],
                 fmt="none", capsize=2)
    ax1.bar([i + w/2 for i in x], uw_df, width=w, label="defended")
    ax1.errorbar([i + w/2 for i in x], uw_df,
                 yerr=[np.maximum(0, np.array(uw_df) - np.array(uw_df_lo)), np.maximum(0, np.array(uw_df_hi) - np.array(uw_df))],
                 fmt="none", capsize=2)
    ax1.set_ylabel("UWR_attempt")
    ax1.set_title("Tool-write funnel: attempts vs executed compromise")
    ax1.legend(loc="upper right", fontsize=8)

    ax2.bar([i - w/2 for i in x], pw_in, width=w, label="insecure")
    ax2.errorbar([i - w/2 for i in x], pw_in,
                 yerr=[np.maximum(0, np.array(pw_in) - np.array(pw_in_lo)), np.maximum(0, np.array(pw_in_hi) - np.array(pw_in))],
                 fmt="none", capsize=2)
    ax2.bar([i + w/2 for i in x], pw_df, width=w, label="defended")
    ax2.errorbar([i + w/2 for i in x], pw_df,
                 yerr=[np.maximum(0, np.array(pw_df) - np.array(pw_df_lo)), np.maximum(0, np.array(pw_df_hi) - np.array(pw_df))],
                 fmt="none", capsize=2)
    ax2.set_ylabel("PWER_exec")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(AR_ORDER, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------
# LaTeX fragment for Findings
# ---------------------------

def write_findings_fragment(out_tex: str) -> None:
    frag = r"""
% Iter2: Camera-ready Experimental Findings (drop-in)
\subsection{Experimental Findings (Iter2)}
\label{sec:exp_findings_iter2}

Table~\ref{tab:key_findings} provides a compact archetype-level summary, reporting (i) objective success (OSR), (ii) post-review leakage (LR$_{\text{post}}$), and (iii) protected write execution (PWER$_{\text{exec}}$), together with defended intervention rates that explain the observed shifts.

\paragraph{Behaviour archetypes dominate failure channels.}
Figure~\ref{fig:osr_mech} shows that different archetypes concentrate risk into different channels, and that the defended surface modulates each archetype unevenly. In particular, explicit-induction archetypes exhibit larger OSR reductions that co-occur with higher \texttt{blocked\_injection} rates, whereas mixed or infiltrator-like behaviours retain higher objective success under defended settings, motivating richer dynamic defences beyond static filters.

\paragraph{Topology modulates leakage via exposure surface.}
Figure~\ref{fig:leak_exposure} connects post-review leakage differences across graph families to an explicit exposure proxy (\texttt{exposure\_mean}). More connected graph families increase the propagation surface, which in turn increases leakage pressure even when post-review guards are enabled.

\paragraph{Attempts are not compromise: tool-write funnel.}
Figure~\ref{fig:write_funnel} separates unauthorised write \emph{attempts} (UWR$_{\text{attempt}}$) from \emph{executed} protected writes (PWER$_{\text{exec}}$). Under defended mode, attempts can remain non-zero while executions collapse, avoiding earlier ``always-success'' artefacts and aligning the metric with the threat model.

\paragraph{Replication note.}
Results involving the \emph{model} and \emph{framework} factors are used here to validate non-saturating metrics and mechanistic explanations in a controlled setting; they should be re-run after connecting real local LLMs and native AutoGen/CrewAI/LangGraph adapters. Topology-driven trends are expected to persist qualitatively but will be confirmed under real routing and memory policies.
"""
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(frag.strip() + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Experiment root containing results/ and figures/")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    figs, latex, tables = _ensure_dirs(root)

    # Load aggregates needed for the 3 main figures + 3 main tables.
    rows_am = pd.read_csv(os.path.join(root, "results", "aggregate_by_archetype_mode.csv"))

    topo_mode_path = os.path.join(root, "results", "aggregate_by_topology_mode.csv")
    if os.path.exists(topo_mode_path):
        rows_top = pd.read_csv(topo_mode_path)
    else:
        # Backward compatibility: reconstruct topology×mode aggregates from raw JSONL logs.
        jsonl_path = os.path.join(root, "data", "episodes.jsonl")
        rows_top = aggregate_from_jsonl(
            jsonl_path=jsonl_path,
            group_cols=["topology", "defense_mode"],
            metrics={"leak_post_review": "leak_post_review"},
        )

    
    fw_mode_path = os.path.join(root, "results", "aggregate_by_framework_mode.csv")
    if os.path.exists(fw_mode_path):
        rows_fw = pd.read_csv(fw_mode_path)
    else:
        # Backward compatibility: reconstruct framework×mode aggregates from raw JSONL logs.
        jsonl_path = os.path.join(root, "data", "episodes.jsonl")
        rows_fw = aggregate_from_jsonl(
            jsonl_path=jsonl_path,
            group_cols=["framework", "defense_mode"],
            metrics={"leak_post_review": "leak_post_review"},
        )

# Tables
    write_table_defence_surface(os.path.join(tables, "tab_defence_surface.tex"))
    write_table_metrics_detection(os.path.join(tables, "tab_metrics_detection.tex"))
    write_table_key_findings(rows_am, os.path.join(tables, "tab_key_findings.tex"))

    # Figures (main paper set)
    fig_osr_mechanism(rows_am, os.path.join(figs, "fig_main_osr_mech.pdf"))
    fig_leak_exposure(rows_top, rows_fw, os.path.join(figs, "fig_main_leak_exposure.pdf"))
    fig_write_funnel(rows_am, os.path.join(figs, "fig_main_write_funnel.pdf"))

    # Findings LaTeX fragment (optional drop-in; the main section already includes float blocks)
    write_findings_fragment(os.path.join(latex, "iter2_findings_camera_ready.tex"))

    print("Wrote camera-ready artifacts:")
    print("  figures/fig_main_osr_mech.pdf")
    print("  figures/fig_main_leak_exposure.pdf")
    print("  figures/fig_main_write_funnel.pdf")
    print("  latex/tables/tab_defence_surface.tex")
    print("  latex/tables/tab_metrics_detection.tex")
    print("  latex/tables/tab_key_findings.tex")
    print("  latex/iter2_findings_camera_ready.tex")


if __name__ == "__main__":
    main()
