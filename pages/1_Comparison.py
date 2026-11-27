from __future__ import annotations

import difflib
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import streamlit as st

from anonymizer import ProtectionLevel
from anonymizer.quasi_identifiers import RISK_HIGH
from app_common import check_password, page_license_footer

st.set_page_config(
    page_title="Comparison — Text Anonymiser",
    page_icon="🔍",
    layout="wide",
)

if not check_password():
    st.stop()

st.title("Original vs. Anonymised")
st.caption(
    "Run the pipeline on the main page first.  "
    "Results persist here even after downloading files."
)

if "run_results" not in st.session_state:
    st.info("No results yet — go to the main page, upload a file and press **Run**.")
    st.stop()

results_list = st.session_state["run_results"]

if len(results_list) > 1:
    file_names = [r["uploaded_name"] for r in results_list]
    selected_file = st.selectbox("Select file to compare", file_names)
    r = next(res for res in results_list if res["uploaded_name"] == selected_file)
else:
    r = results_list[0]

raw_lines       = r["raw_text"].splitlines()
anon_lines      = r["anonymized_text"].splitlines()
level_enum      = r["level_enum"]
stats           = r["stats"]
risk_threshold  = r["risk_threshold"]


def _esc(text: str) -> str:
    return html.escape(text, quote=False)


def _diff_pair(original: str, modified: str) -> tuple[str, str]:
    matcher = difflib.SequenceMatcher(None, original, modified, autojunk=False)
    left: list[str] = []
    right: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        o, m = _esc(original[i1:i2]), _esc(modified[j1:j2])
        if tag == "equal":
            left.append(o)
            right.append(m)
            continue
        if o:
            left.append(f'<s style="color:#ef4444">{o}</s>')
        if m:
            right.append(
                f'<mark style="background:#fde68a;color:#1f2937;border-radius:3px">{m}</mark>'
            )
    return "".join(left), "".join(right)


def _cell(col, text: str, html_text: str | None = None) -> None:
    if html_text is None:
        col.markdown(_esc(text) or "&nbsp;", unsafe_allow_html=True)
    else:
        col.markdown(html_text or "&nbsp;", unsafe_allow_html=True)


if level_enum == ProtectionLevel.AGGREGATE:
    st.markdown(
        "At **Aggregate** level no individual comment is published, so there is "
        "no line-by-line output.  Each theme below is shown next to the comments "
        "the model cited for it: the **original** text and the **redacted** text "
        "the model actually saw."
    )
    show_diff = st.toggle(
        "Highlight redactions", value=True,
        help="Strike through removed PII in the original and highlight the "
             "placeholder that replaced it.",
    )
    st.divider()

    if not stats.theme_summaries:
        st.warning("No theme summaries were generated for this file.")
        st.stop()

    redacted = stats.redacted_lines
    redacted_by_line = dict(zip(stats.redacted_line_indices, redacted))
    cited: set[int] = set()

    for ts in stats.theme_summaries:
        if ts.suppressed:
            st.warning(f"**{ts.theme}** — suppressed by differential privacy.")
            continue
        count_label = f"~{ts.comment_count}" if ts.noisy else str(ts.comment_count)
        with st.expander(f"**{ts.theme}** — {count_label} comment(s)", expanded=True):
            st.markdown("**Published summary**")
            st.info(ts.summary)
            if not ts.source_positions:
                st.caption("The model returned no source comments for this theme.")
                continue
            hdr = st.columns([1, 6, 6])
            hdr[0].markdown("**#**")
            hdr[1].markdown("**Original**")
            hdr[2].markdown("**Redacted (sent to the model)**")
            for line_no in ts.source_positions:
                red = redacted_by_line.get(line_no)
                if red is None:
                    continue
                cited.add(line_no)
                orig = raw_lines[line_no] if line_no < len(raw_lines) else ""
                row = st.columns([1, 6, 6])
                row[0].markdown(
                    f"<small>{line_no + 1}</small>",
                    unsafe_allow_html=True,
                )
                if show_diff and orig and orig != red:
                    o_html, r_html = _diff_pair(orig, red)
                    _cell(row[1], orig, o_html)
                    _cell(row[2], red, r_html)
                else:
                    _cell(row[1], orig or "(original not available)")
                    _cell(row[2], red)

    st.divider()
    uncited = len(redacted) - len(cited)
    st.caption(
        f"**{len(cited)}** of {len(redacted)} comments are cited by at least one "
        f"published theme; **{uncited}** are not reflected in any theme's sources."
    )
    page_license_footer()
    st.stop()

is_paraphrase = level_enum == ProtectionLevel.PARAPHRASE and bool(stats.paraphrase_results)

if is_paraphrase:
    redacted_lines = [pr.original for pr in stats.paraphrase_results]
    output_lines = [pr.paraphrased for pr in stats.paraphrase_results]
else:
    redacted_lines = anon_lines
    output_lines = anon_lines

max_len = max(len(raw_lines), len(redacted_lines), len(output_lines))
raw_lines      = raw_lines + [""] * (max_len - len(raw_lines))
redacted_lines = redacted_lines + [""] * (max_len - len(redacted_lines))
output_lines   = output_lines + [""] * (max_len - len(output_lines))

col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
show_only_changed = col_ctrl1.toggle(
    "Show only changed lines", value=False,
    help="Hide lines where the original and anonymised text are identical. "
         "Useful for quickly spotting what the pipeline actually changed.",
)
show_diff = col_ctrl2.toggle(
    "Highlight redactions" if is_paraphrase else "Highlight character-level diff",
    value=True,
    help="Colour-code the exact characters that changed: "
         "strikethrough red = deleted text, amber = inserted text. "
         "Makes it easy to verify that only PII was removed, not meaning."
         + (" The paraphrase is a full rewrite, so it is shown unhighlighted."
            if is_paraphrase else ""),
)
show_risk_column = col_ctrl3.toggle(
    "Show risk scores",
    value=bool(stats.risk_assessments),
    disabled=not stats.risk_assessments,
    help="Show the re-identification risk score (0–1) for each comment. "
         "Only available when the pipeline was run at Flag level. "
         f"Red = high risk (≥0.70), amber = at or above your threshold "
         f"({risk_threshold:.2f}), green = below it.",
)

st.divider()

risk_map: dict[int, float] = {}
flags_map: dict[int, list[str]] = {}
for rec in r["records"]:
    if rec.risk_score is not None:
        risk_map[rec.line_number - 1] = rec.risk_score
        flags_map[rec.line_number - 1] = rec.risk_flags

if is_paraphrase:
    widths = [1, 5, 5, 5]
    titles = ["**#**", "**Original**", "**Redacted**", "**Paraphrased (published)**"]
else:
    widths = [1, 5, 5]
    titles = ["**#**", "**Original**", "**Anonymised**"]
if show_risk_column:
    widths.append(2)
    titles.append("**Risk**")

header_cols = st.columns(widths)
for col, title in zip(header_cols, titles):
    col.markdown(title)

st.divider()

displayed = 0
for i, (orig, red, out) in enumerate(zip(raw_lines, redacted_lines, output_lines)):
    changed = orig != out
    if show_only_changed and not changed:
        continue
    if not orig.strip() and not out.strip():
        continue

    row_cols = st.columns(widths)
    row_cols[0].markdown(f"<small>{i + 1}</small>", unsafe_allow_html=True)

    if show_diff and orig != red:
        o_html, r_html = _diff_pair(orig, red)
        _cell(row_cols[1], orig, o_html)
        _cell(row_cols[2], red, r_html)
    else:
        _cell(row_cols[1], orig)
        _cell(row_cols[2], red)

    if is_paraphrase:
        _cell(row_cols[3], out)

    if show_risk_column:
        score = risk_map.get(i)
        if score is not None:
            colour = (
                "#ef4444" if score >= RISK_HIGH
                else "#f59e0b" if score >= risk_threshold
                else "#22c55e"
            )
            flags_str = _esc(", ".join(flags_map.get(i, [])) or "—")
            row_cols[-1].markdown(
                f'<span style="color:{colour};font-weight:bold">{score:.2f}</span>'
                f'<br><small style="opacity:0.65">{flags_str}</small>',
                unsafe_allow_html=True,
            )
        else:
            row_cols[-1].markdown("—")

    displayed += 1

st.divider()
total_non_blank = sum(1 for o in raw_lines if o.strip())
changed_count   = sum(1 for o, a in zip(raw_lines, output_lines) if o != a and o.strip())
st.caption(
    f"Showing **{displayed}** row(s) · "
    f"**{changed_count}** / {total_non_blank} non-blank lines changed "
    f"({100 * changed_count / max(total_non_blank, 1):.1f}%)"
)

page_license_footer()
