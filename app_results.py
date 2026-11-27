from __future__ import annotations

import html
import json
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from anonymizer.compliance import sidecar_name
from anonymizer.pipeline import ProtectionLevel
from anonymizer.quasi_identifiers import RISK_HIGH
from anonymizer.source_tags import SOURCE_TAG_RE
from anonymizer.structured import records_to_json
from app_catalogues import default_source_color
from app_review import ACTIONS, EDIT, ReviewStore


def _source_badge(raw_comment: str) -> tuple[str, str]:
    m = SOURCE_TAG_RE.search(raw_comment)
    if not m:
        return raw_comment, ""
    name = m.group(1).strip()
    color = default_source_color(name)
    badge = (
        f" <span style='color:{color};font-size:0.8em'>"
        f"<em>{html.escape(name)}</em></span>"
    )
    return SOURCE_TAG_RE.sub("", raw_comment), badge



def render_results(results_list: list[dict]) -> None:
    if not results_list:
        return
    st.divider()
    st.subheader("Results")

    if len(results_list) == 1:
        file_tabs = [st.container()]
        tab_results = results_list
    else:
        tab_names = [r["uploaded_name"] for r in results_list]
        file_tabs = st.tabs(tab_names)
        tab_results = results_list

    for tab, r in zip(file_tabs, tab_results):
        with tab:
            anonymized_text = r["anonymized_text"]
            stats           = r["stats"]
            output_filename = r["output_filename"]
            level_enum      = r["level_enum"]
            risk_threshold  = r["risk_threshold"]
            dp_min_group    = r["dp_min_group"]
            file_key        = r["uploaded_name"].replace(".", "_")

            if len(results_list) > 1:
                st.markdown(f"### {r['uploaded_name']}")

            cols = st.columns(4)
            cols[0].metric("Total lines", stats.total_lines)
            cols[1].metric(
                "Modified",
                stats.modified_lines,
                delta=f"{100 * stats.modified_lines / max(stats.total_lines, 1):.1f}%",
                delta_color="normal",
            )
            cols[2].metric("Redactions", stats.total_redactions)
            cols[3].metric("Speed", f"{stats.lines_per_second:.1f} lines/s")

            if stats.redactions_by_label:
                chart_col, terms_col = st.columns(2)
                with chart_col:
                    st.markdown("**Redactions by type**")
                    chart_data = pd.DataFrame(
                        {"Count": stats.redactions_by_label},
                    ).sort_values("Count", ascending=False)
                    st.bar_chart(chart_data, color="#22d3ee")
                with terms_col:
                    st.markdown(f"**Top {len(stats.top_terms)} redacted terms**")
                    if stats.top_terms:
                        df = pd.DataFrame(stats.top_terms, columns=["Term", "Occurrences"])
                        df.index = df.index + 1
                        st.dataframe(df, use_container_width=True)
                    else:
                        st.info("No terms recorded.")
            else:
                st.info("No PII detected in the uploaded file.")

            st.divider()

            if level_enum == ProtectionLevel.REDACT:
                st.subheader("Redacted output")
                st.text_area("output", value=anonymized_text, height=350, label_visibility="collapsed", key=f"{file_key}_output")

            elif level_enum == ProtectionLevel.FLAG:
                st.subheader("Redacted output + risk scores")

                if stats.risk_assessments:
                    lines_flag = anonymized_text.split("\n")
                    rows = []
                    non_blank_lines = []
                    for idx, (line, assessment) in enumerate(
                        zip(lines_flag, stats.risk_assessments), 1
                    ):
                        if not line.strip():
                            continue
                        non_blank_lines.append(line)
                        rows.append({
                            "Line": idx,
                            "Risk": assessment.score,
                            "Flags": ", ".join(assessment.flags) if assessment.flags else "—",
                            "Comment": line[:120] + ("…" if len(line) > 120 else ""),
                        })

                    if rows:
                        df_flags = pd.DataFrame(rows)

                        flagged_count = sum(1 for row in rows if row["Risk"] >= risk_threshold)
                        fc1, fc2 = st.columns(2)
                        fc1.metric("Flagged comments", flagged_count)
                        fc2.metric(
                            "Flagged %",
                            f"{100 * flagged_count / max(len(rows), 1):.1f}%",
                        )

                        def _risk_color(val: float) -> str:
                            if val >= RISK_HIGH:
                                return "background-color: #ef444480"
                            if val >= risk_threshold:  # noqa: B023
                                return "background-color: #eab30880"
                            return ""

                        styled = df_flags.style.map(_risk_color, subset=["Risk"])
                        st.dataframe(styled, use_container_width=True, height=400)

                        flagged_rows = [
                            (i, row, non_blank_lines[i])
                            for i, row in enumerate(rows)
                            if row["Risk"] >= risk_threshold
                        ]
                        if flagged_rows:
                            st.divider()
                            st.subheader("Human review — flagged comments")
                            st.caption(
                                "Each comment below scored at or above the risk threshold. "
                                "Choose **Approve** to include it as-is, **Edit** to "
                                "rewrite it manually, or **Suppress** to drop it from "
                                "the final output."
                            )

                            if "review_decisions" not in st.session_state:
                                st.session_state.review_decisions = {}
                            review = ReviewStore(st.session_state.review_decisions)

                            for list_idx, row, original_line in flagged_rows:
                                key_prefix = f"{file_key}_review_{list_idx}"
                                with st.expander(
                                    f"Line {row['Line']} — Risk {row['Risk']:.2f} "
                                    f"· {row['Flags']}",
                                    expanded=True,
                                ):
                                    st.code(original_line, language=None)
                                    action = st.radio(
                                        "Action",
                                        list(ACTIONS),
                                        horizontal=True,
                                        key=f"{key_prefix}_action",
                                    )
                                    edited_text = original_line
                                    if action == EDIT:
                                        edited_text = st.text_area(
                                            "Edited comment",
                                            value=original_line,
                                            key=f"{key_prefix}_edit",
                                        )
                                    review.record(
                                        file_key,
                                        list_idx,
                                        action,
                                        original=original_line,
                                        edited=edited_text,
                                    )

                            reviewed_lines = review.reviewed_lines(file_key, non_blank_lines)
                            reviewed_output = "\n".join(reviewed_lines)
                            suppressed_count = review.suppressed_count(file_key)
                            st.info(
                                f"Reviewed output: **{len(reviewed_lines)}** comments "
                                f"({suppressed_count} suppressed)."
                            )
                            st.download_button(
                                label="Download reviewed output",
                                data=reviewed_output.encode("utf-8"),
                                file_name=f"{os.path.splitext(output_filename)[0]}_reviewed.txt",
                                mime="text/plain",
                                key=f"{file_key}_dl_reviewed",
                            )
                else:
                    st.info("No risk assessments generated.")

                st.text_area("Full redacted text", value=anonymized_text, height=250, key=f"{file_key}_full_redacted")

            elif level_enum == ProtectionLevel.PARAPHRASE:
                st.subheader("Side-by-side: redacted vs. paraphrased")

                if stats.paraphrase_results:
                    st.caption(
                        "Each row pairs one redacted comment with its rewrite. "
                        "The **Comparison** page also shows the original text."
                    )
                    head_l, head_r = st.columns(2)
                    head_l.markdown("**Redacted (input to the model)**")
                    head_r.markdown("**Paraphrased (published)**")

                    for pr in stats.paraphrase_results:
                        if not pr.original.strip():
                            continue
                        row_l, row_r = st.columns(2)
                        row_l.text(pr.original)
                        row_r.text(pr.paraphrased)

                    st.divider()
                    st.subheader("Full paraphrased output")
                    st.text_area("output", value=anonymized_text, height=350, label_visibility="collapsed", key=f"{file_key}_paraphrase_output")
                else:
                    st.warning("No paraphrase results generated.")

            elif level_enum == ProtectionLevel.AGGREGATE:
                st.subheader("Aggregated theme summaries")

                if stats.dp_enabled:
                    st.info(
                        f"Differential privacy enabled — per-count ε={stats.dp_epsilon} "
                        f"(Geometric mechanism, pure ε-DP; total spend scales with the "
                        f"number of published themes). "
                        f"{stats.dp_suppressed_themes} theme(s) suppressed. "
                        "Only the comment counts are DP-noised — the theme summaries "
                        "themselves are NOT differentially private."
                    )

                if stats.theme_summaries:
                    _cited = {
                        line: (num, text)
                        for num, (line, text) in enumerate(
                            zip(stats.redacted_line_indices, stats.redacted_lines), 1
                        )
                    }

                    show_sources = st.toggle(
                        "Show source comments per theme",
                        value=False,
                        key=f"{file_key}_show_sources",
                        help=(
                            "Reveals the specific (already-redacted) comments the LLM drew on "
                            "when writing each theme summary and subtheme.\n\n"
                            "Useful for verifying the LLM's interpretation and checking that "
                            "no sensitive phrasing leaked through.\n\n"
                            "Each comment is shown with its source label (e.g. *Discussion Forum*, "
                            "*Suggestion Box*) colour-coded by origin. Subthemes are "
                            "individually expandable."
                        ),
                    )

                    dp_noised = any(ts.noisy for ts in stats.theme_summaries)
                    if show_sources and dp_noised:
                        st.warning(
                            "The source comments listed below are not differentially "
                            "private: anyone who counts them learns the exact number "
                            "behind each noised count. Keep this view to yourself; "
                            "share only the summaries and the noised counts."
                        )

                    for ts in stats.theme_summaries:
                        if ts.suppressed:
                            st.warning(
                                f"**{ts.theme}** — suppressed (noised count below "
                                f"{dp_min_group})"
                            )
                            continue

                        count_label = f"~{ts.comment_count}" if ts.noisy else str(ts.comment_count)
                        with st.expander(
                            f"**{ts.theme}** — {count_label} comment(s)",
                            expanded=True,
                        ):
                            st.write(ts.summary)

                            if ts.subthemes:
                                st.markdown("**Subthemes**")
                                for sub in ts.subthemes:
                                    if show_sources and sub.source_positions:
                                        sub_comments = [
                                            _cited[line]
                                            for line in sub.source_positions
                                            if line in _cited
                                        ]
                                        sub_label = (
                                            sub.name if ts.noisy
                                            else f"{sub.name} ({len(sub_comments)} comment(s))"
                                        )
                                        with st.expander(
                                            sub_label,
                                            expanded=False,
                                        ):
                                            for idx, comment in sub_comments:
                                                clean, badge = _source_badge(comment)
                                                clean = html.escape(clean, quote=False)
                                                st.markdown(
                                                    f"<small style='opacity:0.65'>#{idx}</small>"
                                                    f"  {clean}{badge}",
                                                    unsafe_allow_html=True,
                                                )
                                    else:
                                        st.markdown(f"- {sub.name}")

                            if ts.recommendations:
                                st.markdown("**Recommendations**")
                                for rec in ts.recommendations:
                                    st.markdown(f"1. {rec}")

                            if show_sources and ts.source_positions:
                                st.markdown("---")
                                st.caption(
                                    "**Contributing comments** "
                                    "(redacted — PII replaced with placeholders)"
                                    if ts.noisy else
                                    f"**{len(ts.source_positions)} contributing comment(s)** "
                                    "(redacted — PII replaced with placeholders)"
                                )
                                for line in ts.source_positions:
                                    if line in _cited:
                                        idx, comment = _cited[line]
                                        clean, badge = _source_badge(comment)
                                        clean = html.escape(clean, quote=False)
                                        st.markdown(
                                            f"<small style='opacity:0.65'>#{idx}</small>  "
                                            f"{clean}{badge}",
                                            unsafe_allow_html=True,
                                        )
                            elif show_sources and not ts.source_positions:
                                st.caption("⚠️ No source indices returned by the LLM for this theme — re-run to get them.")
                else:
                    st.warning("No theme summaries generated.")

                st.divider()
                st.subheader("Raw JSON output")
                st.code(anonymized_text, language="json")

            if stats.redaction_key:
                st.divider()
                st.subheader("Redaction Key")
                st.caption(
                    "Each distinct redacted word was assigned a unique numbered identifier. "
                    "The table maps identifiers back to the original words."
                )
                key_rows = [
                    {"Identifier": k, "Original word": v}
                    for k, v in sorted(stats.redaction_key.items())
                ]
                key_df = pd.DataFrame(key_rows)
                st.dataframe(key_df, use_container_width=True, hide_index=True)

                with st.expander("Key as JSON", expanded=False):
                    key_json_display = json.dumps(stats.redaction_key, indent=2, ensure_ascii=False)
                    st.code(key_json_display, language="json")

                _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                _key_download = json.dumps({
                    "timestamp": datetime.now().isoformat(),
                    "source_file": r["uploaded_name"],
                    "redaction_key": stats.redaction_key,
                }, indent=2, ensure_ascii=False)
                st.download_button(
                    label="Download redaction key (JSON)",
                    data=_key_download.encode("utf-8"),
                    file_name=f"redaction_key_{_ts}.json",
                    mime="application/json",
                    key=f"{file_key}_dl_key",
                )

            st.divider()

            if level_enum != ProtectionLevel.AGGREGATE and (
                stats.paraphrase_results or stats.risk_assessments or level_enum == ProtectionLevel.REDACT
            ):
                structured_records = r["records"]
                if structured_records:
                    json_download = records_to_json(structured_records, metadata={"level": level_enum.value})
                    st.download_button(
                        label="Download structured JSON",
                        data=json_download.encode("utf-8"),
                        file_name=f"{os.path.splitext(output_filename)[0]}.json",
                        mime="application/json",
                        key=f"{file_key}_dl_structured_json",
                    )

            ext = ".json" if level_enum == ProtectionLevel.AGGREGATE else ".txt"
            st.download_button(
                label="Download output",
                data=anonymized_text.encode("utf-8"),
                file_name=output_filename,
                mime="application/json" if ext == ".json" else "text/plain",
                type="primary",
                key=f"{file_key}_dl_output",
            )

            if r["gen_provenance"] or r["gen_ropa"]:
                st.divider()
                st.subheader("Provenance & compliance records")

                if r["gen_provenance"] and r["prov_json_str"]:
                    with st.expander("PROV-O provenance record", expanded=True):
                        st.caption(
                            f"Bundle ID: `{r['bundle_id']}` · "
                            f"Input SHA-256: `{r['content_sha256'][:16]}…`"
                        )
                        prov_tabs = st.tabs(["Plain JSON", "JSON-LD (PROV-O)"])
                        with prov_tabs[0]:
                            st.json(r["prov_plain_dict"])
                        with prov_tabs[1]:
                            st.json(r["prov_jsonld_dict"])

                    st.download_button(
                        label="Download provenance (.prov.json)",
                        data=r["prov_json_str"].encode("utf-8"),
                        file_name=sidecar_name(output_filename, "prov"),
                        mime="application/json",
                        key=f"{file_key}_dl_prov",
                    )

                if r["gen_ropa"] and r["ropa_json_str"]:
                    with st.expander("GDPR Article 30 — RoPA entry", expanded=True):
                        entry = r["ropa_entry_dict"]["ropa_entry"]

                        info_col, tech_col = st.columns(2)
                        with info_col:
                            st.markdown("**Controller**")
                            st.write(entry["controller"])
                            st.markdown("**Processing activity**")
                            st.write(entry["processing_activity"])
                            st.markdown("**Data subjects**")
                            st.write(", ".join(entry["data_subjects"]["categories"]))
                            st.markdown("**Transfers outside EEA**")
                            st.write(entry["transfers_outside_eea"])
                        with tech_col:
                            st.markdown("**Technical measures**")
                            st.write(entry["technical_measures"])
                            st.markdown("**Retention**")
                            st.write(entry["retention"])
                            dpia = entry["dpia"]
                            required_label = "⚠️ Yes" if dpia["required"] else "✅ No"
                            st.markdown(f"**DPIA required:** {required_label}")
                            st.caption(dpia["reason"])

                    st.download_button(
                        label="Download RoPA entry (.ropa.json)",
                        data=r["ropa_json_str"].encode("utf-8"),
                        file_name=sidecar_name(output_filename, "ropa"),
                        mime="application/json",
                        key=f"{file_key}_dl_ropa",
                    )
