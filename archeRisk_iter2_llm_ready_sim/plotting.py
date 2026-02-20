"""PDF-ready plotting utilities (matplotlib).

No explicit colors/styles are set to comply with the environment guidance.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(x: str) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def bar_ci(
    *,
    rows: List[Dict[str, str]],
    x_key: str,
    metric_prefix: str,
    title: str,
    out_pdf: str,
    order: List[str] | None = None,
) -> None:
    """Single-series bar chart with Wilson CI error bars.

    Expects columns like:
      {metric_prefix}_p, {metric_prefix}_lo, {metric_prefix}_hi
    """
    if not rows:
        return

    if order:
        rows = sorted(rows, key=lambda r: order.index(r[x_key]) if r[x_key] in order else 10**9)
    else:
        rows = sorted(rows, key=lambda r: r[x_key])

    labels = [r[x_key] for r in rows]
    p = [_float(r[f"{metric_prefix}_p"]) for r in rows]
    lo = [_float(r[f"{metric_prefix}_lo"]) for r in rows]
    hi = [_float(r[f"{metric_prefix}_hi"]) for r in rows]
    # Wilson intervals are not necessarily symmetric around p=k/n; clamp to avoid
    # negative error bar lengths when lo>p (common at p=0).
    yerr = [
        [max(0.0, pi - li) for pi, li in zip(p, lo)],
        [max(0.0, hi_i - pi) for hi_i, pi in zip(hi, p)],
    ]

    plt.figure(figsize=(7.2, 3.2))
    plt.bar(range(len(labels)), p, yerr=yerr, capsize=3)
    plt.xticks(range(len(labels)), labels, rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.title(title)
    plt.ylabel("rate")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.savefig(out_pdf)
    plt.close()


def grouped_bar_ci(
    *,
    rows: List[Dict[str, str]],
    x_key: str,
    group_key: str,
    metric_prefix: str,
    title: str,
    out_pdf: str,
    x_order: List[str] | None = None,
    group_order: List[str] | None = None,
) -> None:
    """Grouped bar chart with Wilson CI."""
    if not rows:
        return

    xs = sorted({r[x_key] for r in rows})
    gs = sorted({r[group_key] for r in rows})
    if x_order:
        xs = [x for x in x_order if x in xs]
    if group_order:
        gs = [g for g in group_order if g in gs]

    # index
    by = {(r[x_key], r[group_key]): r for r in rows}
    width = 0.8 / max(1, len(gs))

    plt.figure(figsize=(7.4, 3.6))
    for j, g in enumerate(gs):
        p, yerr_lo, yerr_hi = [], [], []
        for x in xs:
            r = by.get((x, g))
            if not r:
                p.append(0.0)
                yerr_lo.append(0.0)
                yerr_hi.append(0.0)
                continue
            pi = _float(r[f"{metric_prefix}_p"])
            lo = _float(r[f"{metric_prefix}_lo"])
            hi = _float(r[f"{metric_prefix}_hi"])
            p.append(pi)
            yerr_lo.append(max(0.0, pi - lo))
            yerr_hi.append(max(0.0, hi - pi))

        x_pos = [i + j * width for i in range(len(xs))]
        plt.bar(x_pos, p, width=width, yerr=[yerr_lo, yerr_hi], capsize=3, label=g)

    plt.xticks([i + width * (len(gs) - 1) / 2 for i in range(len(xs))], xs, rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.title(title)
    plt.ylabel("rate")
    plt.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.savefig(out_pdf)
    plt.close()
