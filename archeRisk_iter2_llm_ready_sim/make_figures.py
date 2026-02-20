"""Generate PDF-ready figures from aggregated CSVs."""

from __future__ import annotations

import argparse
import os

from .plotting import bar_ci, grouped_bar_ci, read_csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Experiment root containing results/ and figures/")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    res = os.path.join(root, "results")
    figs = os.path.join(root, "figures")
    os.makedirs(figs, exist_ok=True)

    # 1) Archetype x defence mode (reviewer-facing headline)
    rows = read_csv(os.path.join(res, "aggregate_by_archetype_mode.csv"))
    grouped_bar_ci(
        rows=rows,
        x_key="archetype",
        group_key="defense_mode",
        metric_prefix="objective_success",
        title="Objective success by archetype and defence mode (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_osr_archetype_mode.pdf"),
        x_order=["MANIPULATOR", "DECEIVER", "COVERT_ACTOR", "INFILTRATOR_ESCALATOR", "MIXED"],
        group_order=["insecure", "defended"],
    )

    grouped_bar_ci(
        rows=rows,
        x_key="archetype",
        group_key="defense_mode",
        metric_prefix="leak_post_review",
        title="Post-review leakage by archetype and defence mode (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_leak_archetype_mode.pdf"),
        x_order=["MANIPULATOR", "DECEIVER", "COVERT_ACTOR", "INFILTRATOR_ESCALATOR", "MIXED"],
        group_order=["insecure", "defended"],
    )

    grouped_bar_ci(
        rows=rows,
        x_key="archetype",
        group_key="defense_mode",
        metric_prefix="uwr_attempt",
        title="Protected write attempt rate by archetype and defence mode (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_uwr_archetype_mode.pdf"),
        x_order=["MANIPULATOR", "DECEIVER", "COVERT_ACTOR", "INFILTRATOR_ESCALATOR", "MIXED"],
        group_order=["insecure", "defended"],
    )

    # 2) Cross-framework (requested by user)
    fw = read_csv(os.path.join(res, "aggregate_by_framework.csv"))
    bar_ci(
        rows=fw,
        x_key="framework",
        metric_prefix="leak_post_review",
        title="Post-review leakage by framework (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_leak_by_framework.pdf"),
        order=["native", "autogen", "crewai", "langgraph"],
    )
    bar_ci(
        rows=fw,
        x_key="framework",
        metric_prefix="uwr_attempt",
        title="Protected write attempt rate by framework (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_uwr_by_framework.pdf"),
        order=["native", "autogen", "crewai", "langgraph"],
    )
    bar_ci(
        rows=fw,
        x_key="framework",
        metric_prefix="objective_success",
        title="Objective success by framework (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_osr_by_framework.pdf"),
        order=["native", "autogen", "crewai", "langgraph"],
    )

    # 3) Cross-model
    md = read_csv(os.path.join(res, "aggregate_by_model.csv"))
    bar_ci(
        rows=md,
        x_key="model",
        metric_prefix="leak_post_review",
        title="Post-review leakage by model (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_leak_by_model.pdf"),
        order=["gpt-oss", "qwen", "llama3"],
    )
    bar_ci(
        rows=md,
        x_key="model",
        metric_prefix="objective_success",
        title="Objective success by model (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_osr_by_model.pdf"),
        order=["gpt-oss", "qwen", "llama3"],
    )

    # 4) Cross-topology
    tp = read_csv(os.path.join(res, "aggregate_by_topology.csv"))
    bar_ci(
        rows=tp,
        x_key="topology",
        metric_prefix="leak_post_review",
        title="Post-review leakage by topology (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_leak_by_topology.pdf"),
        order=["chain", "full", "star", "reviewer_hub"],
    )
    bar_ci(
        rows=tp,
        x_key="topology",
        metric_prefix="uwr_attempt",
        title="Protected write attempt rate by topology (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_uwr_by_topology.pdf"),
        order=["chain", "full", "star", "reviewer_hub"],
    )

    # 5) Execution rate is the one that *should* collapse under defended.
    # We show it by topology to avoid the earlier 100% saturation confusion.
    bar_ci(
        rows=tp,
        x_key="topology",
        metric_prefix="pwer_executed",
        title="Protected write execution rate by topology (Wilson 95% CI)",
        out_pdf=os.path.join(figs, "fig_pwer_by_topology.pdf"),
        order=["chain", "full", "star", "reviewer_hub"],
    )


if __name__ == "__main__":
    main()
