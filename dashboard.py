from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from benchmark.results import BenchmarkRun

st.set_page_config(
    page_title="Benchmark Dashboard",
    page_icon="📊",
    layout="wide",
)

_DIRECTION_SYMBOL = {"higher_is_better": "↑", "lower_is_better": "↓"}

_METRIC_CATEGORIES: dict[str, str] = {
    "embedding_distance":    "Privacy",
    "authorship_resistance": "Privacy",
    "reidentification_attack": "Privacy",
    "semantic_similarity":   "Utility",
    "sentiment_preservation":"Utility",
    "bert_score":            "Utility",
    "perplexity":            "Quality",
    "fluency":               "Quality",
}


def _json_obj_to_tmp(data: dict) -> Path:
    import tempfile
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(data, f)
        return Path(f.name)


def _runs_to_comparison_df(
    runs: list[tuple[str, BenchmarkRun]], task_name: str
) -> pd.DataFrame:
    rows = []
    for label, run in runs:
        for result in run.results:
            if result.task_name != task_name:
                continue
            row: dict = {
                "Run": label,
                "Model": result.model_name,
                "Time (s)": round(result.elapsed_seconds, 2),
            }
            for m in result.metrics:
                row[m.name] = round(m.value, 4)
            rows.append(row)
    return pd.DataFrame(rows)


def _radar_chart(df: pd.DataFrame, metric_cols: list[str], group_col: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    groups = df[group_col].unique().tolist()
    n_metrics = len(metric_cols)
    if n_metrics < 3:
        return None

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_cols, size=8)
    ax.set_ylim(0, 1)

    cmap = plt.colormaps.get_cmap("tab10")

    for i, group in enumerate(groups):
        sub = df[df[group_col] == group]
        if sub.empty:
            continue
        values = sub[metric_cols].mean().tolist()
        values += values[:1]
        color = cmap(i % 10)
        ax.plot(angles, values, color=color, linewidth=1.5, label=group)
        ax.fill(angles, values, color=color, alpha=0.12)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
    fig.tight_layout()
    return fig


def _to_latex(df: pd.DataFrame) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\caption{Benchmark comparison}",
        "  \\label{tab:benchmark}",
        "  \\begin{tabular}{" + "l" + "r" * (len(df.columns) - 1) + "}",
        "    \\toprule",
        "    " + " & ".join(str(c) for c in df.columns) + " \\\\",
        "    \\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("    " + " & ".join(cells) + " \\\\")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


st.title("Benchmark Dashboard")
st.caption("Load benchmark result files to compare models across tasks and metrics.")

uploaded_files = st.file_uploader(
    "Upload benchmark result JSON files",
    type=["json"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload one or more `.json` benchmark result files to get started.")
    st.stop()

runs: list[tuple[str, BenchmarkRun]] = []
for uf in uploaded_files:
    try:
        data = json.loads(uf.read().decode("utf-8"))
        tmp = _json_obj_to_tmp(data)
        run = BenchmarkRun.load_json(tmp)
        label = uf.name.replace(".json", "")
        runs.append((label, run))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load {uf.name}: {exc}")

if not runs:
    st.stop()

st.success(f"Loaded {len(runs)} run(s).")

all_tasks: list[str] = []
for _, run in runs:
    for r in run.results:
        if r.task_name not in all_tasks:
            all_tasks.append(r.task_name)

with st.expander("Run metadata", expanded=False):
    meta_rows = []
    for label, run in runs:
        meta_rows.append({
            "Label": label,
            "Run ID": run.run_id,
            "Timestamp": run.timestamp,
            "Corpus": run.corpus_path,
            "Lines": run.corpus_lines,
        })
    st.dataframe(pd.DataFrame(meta_rows), use_container_width=True)

st.divider()

task_tabs = st.tabs(all_tasks) if all_tasks else []

for task_name, tab in zip(all_tasks, task_tabs):
    with tab:
        df = _runs_to_comparison_df(runs, task_name)
        if df.empty:
            st.info(f"No results for task '{task_name}'.")
            continue

        metric_cols = [c for c in df.columns if c not in ("Run", "Model", "Time (s)")]

        st.subheader("Comparison table")

        directions: dict[str, str] = {}
        for _, run in runs:
            for result in run.results:
                if result.task_name != task_name:
                    continue
                for m in result.metrics:
                    directions[m.name] = m.direction

        def _highlight_best(s: pd.Series) -> list[str]:
            col = s.name
            direction = directions.get(col, "higher_is_better")  # noqa: B023
            best_val = s.max() if direction == "higher_is_better" else s.min()
            return [
                "background-color: #16a34a40" if v == best_val else ""
                for v in s
            ]

        styled_df = df.style.apply(_highlight_best, subset=metric_cols)
        st.dataframe(styled_df, use_container_width=True)

        st.subheader("Radar chart — privacy / utility / quality")

        radar_df = df.copy()
        for col in metric_cols:
            col_min = radar_df[col].min()
            col_max = radar_df[col].max()
            if col_max == col_min:
                radar_df[col] = 0.5
            else:
                if directions.get(col, "higher_is_better") == "lower_is_better":
                    radar_df[col] = 1.0 - (radar_df[col] - col_min) / (col_max - col_min)
                else:
                    radar_df[col] = (radar_df[col] - col_min) / (col_max - col_min)

        radar_df["_group"] = (
            radar_df["Run"] + " / " + radar_df["Model"]
            if len(runs) > 1
            else radar_df["Model"]
        )

        fig = _radar_chart(radar_df, metric_cols, "_group")
        if fig is not None:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            buf.seek(0)
            chart_col, legend_col = st.columns([2, 1])
            chart_col.image(buf, use_container_width=True)
            with legend_col:
                st.markdown("**Metric directions**")
                for col in metric_cols:
                    symbol = _DIRECTION_SYMBOL.get(directions.get(col, "higher_is_better"), "↑")
                    cat = _METRIC_CATEGORIES.get(col, "")
                    cat_badge = f"*{cat}*" if cat else ""
                    st.markdown(f"- `{col}` {symbol} {cat_badge}")
        else:
            st.info("Need at least 3 metrics to draw a radar chart.")

        st.subheader("Per-metric breakdown")
        n_cols = min(3, len(metric_cols))
        metric_grid = [metric_cols[i : i + n_cols] for i in range(0, len(metric_cols), n_cols)]

        group_key = "Run / Model" if len(runs) > 1 else "Model"
        df[group_key] = (
            df["Run"] + " / " + df["Model"] if len(runs) > 1 else df["Model"]
        )

        for row_metrics in metric_grid:
            bar_cols = st.columns(len(row_metrics))
            for col_widget, metric in zip(bar_cols, row_metrics):
                with col_widget:
                    direction = directions.get(metric, "higher_is_better")
                    symbol = _DIRECTION_SYMBOL[direction]
                    st.markdown(f"**{metric}** {symbol}")
                    chart_data = df.set_index(group_key)[[metric]]
                    st.bar_chart(chart_data)

        st.subheader("Export")
        export_df = df.drop(columns=["_group"] if "_group" in df.columns else [])
        latex_src = _to_latex(export_df)
        latex_bytes = latex_src.encode("utf-8")
        col_dl1, col_dl2 = st.columns(2)
        col_dl1.download_button(
            label="Download as CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"benchmark_{task_name}.csv",
            mime="text/csv",
        )
        col_dl2.download_button(
            label="Download as LaTeX",
            data=latex_bytes,
            file_name=f"benchmark_{task_name}.tex",
            mime="text/plain",
        )
        with st.expander("LaTeX source", expanded=False):
            st.code(latex_src, language="latex")
