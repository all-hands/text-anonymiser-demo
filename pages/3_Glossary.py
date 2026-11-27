from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import streamlit as st

from anonymizer.quasi_identifiers import RISK_HIGH, RISK_MEDIUM
from app_common import check_password, page_license_footer

st.set_page_config(
    page_title="Glossary — Text Anonymiser",
    page_icon="📖",
    layout="wide",
)

if not check_password():
    st.stop()

st.title("Glossary")
st.caption(
    "Plain-language definitions of every technical term used in this tool. "
    "Use the search box or browse by category."
)

search = st.text_input("🔍 Search terms", placeholder="e.g. quasi-identifier, epsilon, k-anonymity")

TERMS: list[dict] = [
    {
        "term": "Direct Identifier (DI)",
        "category": "Identifiers",
        "short": "An attribute that uniquely names a person on its own.",
        "long": (
            "Examples: full name, email address, phone number, student ID, passport number.\n\n"
            "A direct identifier is sufficient by itself to link a record to a specific individual. "
            "This tool detects and replaces them with typed placeholders:\n\n"
            "- `Sara Oliveira` → `[NAME]`\n"
            "- `sara@example.edu` → `[EMAIL]`\n"
            "- `+44 7700 900 123` → `[PHONE]`\n\n"
            "Removing DIs is the bare minimum of any anonymisation process — but it is not enough "
            "on its own, because quasi-identifiers can still identify someone."
        ),
        "importance": "Must always be removed before sharing feedback.",
    },
    {
        "term": "Quasi-identifier (QI)",
        "category": "Identifiers",
        "short": "An attribute that is harmless alone but identifying in combination with others.",
        "long": (
            "A single quasi-identifier doesn't name anyone, but several combined can narrow the "
            "pool of possible authors down to one person.\n\n"
            "**Classic example (Latanya Sweeney, 1997):** 87% of the US population could be "
            "uniquely identified using only *date of birth + gender + ZIP code* — none of which "
            "are considered personal data individually.\n\n"
            "**In course feedback, common QIs are:**\n"
            "- Nationality / home country\n"
            "- Programme and year (e.g. MSc Chemistry, 2024)\n"
            "- Part-time vs full-time status\n"
            "- Exchange student status\n"
            "- Role / job title mentioned\n"
            "- Age group or professional background\n\n"
            "**Why it matters:** even after all names are removed, a comment reading "
            "*'as the only exchange student from Portugal in the cohort…'* is trivially "
            "re-identifiable by anyone with access to enrollment records.\n\n"
            "This tool detects QI-triggering phrases using heuristic pattern matching and "
            "flags them for human review."
        ),
        "importance": "The main reason redaction alone is insufficient — QIs must also be addressed.",
    },
    {
        "term": "Sensitive Attribute",
        "category": "Identifiers",
        "short": "The piece of information we actually want to protect — the content of the feedback.",
        "long": (
            "In the privacy literature, records have three parts:\n"
            "1. **Identifiers** — link to a person (name, ID)\n"
            "2. **Quasi-identifiers** — can link to a person in combination\n"
            "3. **Sensitive attributes** — the data we want to protect\n\n"
            "In course feedback, the sensitive attribute is the **complaint or opinion itself** — "
            "e.g. 'the grading was unfair', 'I didn't enjoy the teaching style'.\n\n"
            "Privacy models like k-Anonymity, l-Diversity, and t-Closeness are specifically "
            "designed to prevent sensitive attributes from being linked to specific individuals "
            "via their quasi-identifiers."
        ),
        "importance": "Defines what you are protecting — the reason for anonymisation.",
    },

    {
        "term": "k-Anonymity",
        "category": "Privacy Models",
        "short": "Every record must be indistinguishable from at least k−1 others on quasi-identifiers.",
        "long": (
            "Proposed by Latanya Sweeney (2002). A dataset satisfies k-Anonymity if for every "
            "combination of quasi-identifier values, at least k records share that combination.\n\n"
            "**Example (k = 3):**\n"
            "If 3 students share the QI profile *(female, MSc Chemistry, 2024, exchange)*, "
            "an attacker who knows those attributes cannot determine which of the 3 wrote a "
            "given comment.\n\n"
            "**In this tool:** equivalence classes are groups of comments sharing the same "
            "detected QI types and text-length bucket. The k-Anonymity tab shows the "
            "distribution of class sizes — classes smaller than target k are highlighted red.\n\n"
            "**Known weakness:** does not protect against attacks using the sensitive attribute "
            "itself (→ see l-Diversity)."
        ),
        "importance": "Minimum threshold for publishing individual records.",
    },
    {
        "term": "Equivalence Class",
        "category": "Privacy Models",
        "short": "A group of records that are indistinguishable on quasi-identifier attributes.",
        "long": (
            "An equivalence class contains all records that share the same QI profile. "
            "Within a class, an attacker cannot tell which specific record belongs to which person.\n\n"
            "**Example:** all comments that triggered `(PERSON, ORG)` flags and are medium-length "
            "form one equivalence class. If that class contains 6 comments, k = 6 for that group.\n\n"
            "**In the treemap:** each rectangle is one equivalence class. Area represents size "
            "(bigger = more comments = safer). Colour goes red (small, risky) → green (large, safe).\n\n"
            "Singletons (classes of size 1) are the most dangerous — a unique QI profile means "
            "the comment can be linked to exactly one person."
        ),
        "importance": "The building block of k-Anonymity, l-Diversity, and t-Closeness.",
    },
    {
        "term": "l-Diversity",
        "category": "Privacy Models",
        "short": "Each equivalence class must contain at least l distinct values of the sensitive attribute.",
        "long": (
            "Proposed by Machanavajjhala et al. (2007) to fix a weakness in k-Anonymity.\n\n"
            "**The problem k-Anonymity misses:** imagine 5 comments sharing a QI profile (k=5 ✅), "
            "but all 5 are negative complaints about the same topic. An attacker knows the comment "
            "must be negative — the sensitive content is exposed even without knowing the author.\n\n"
            "l-Diversity requires each group to contain at least l *well-represented, diverse* "
            "values of the sensitive attribute, preventing this leakage.\n\n"
            "**In this tool:** the sensitive attribute is the risk tier (low / medium / high). "
            "A class with l = 1 has only one risk tier — all comments are either all low-risk "
            "or all high-risk. l = 3 means all three tiers are represented.\n\n"
            "**Known weakness:** does not account for the relative proportion of values "
            "(→ see t-Closeness)."
        ),
        "importance": "Prevents sensitive attribute inference even when k-Anonymity is satisfied.",
    },
    {
        "term": "t-Closeness",
        "category": "Privacy Models",
        "short": "The distribution of sensitive values within each group must be ≤ t away from the global distribution.",
        "long": (
            "Proposed by Li et al. (2007) to fix a weakness in l-Diversity.\n\n"
            "**The problem l-Diversity misses:** a group might have l = 3 (all tiers present), "
            "but 95% of its comments are high-risk. An attacker knows comments in this group are "
            "probably high-risk — the skewed distribution reveals information even though all "
            "three values are technically present.\n\n"
            "t-Closeness requires each group's distribution of sensitive values to be no more "
            "than t away from the overall dataset distribution (measured by Earth Mover's Distance, EMD).\n\n"
            "**Example:** if globally 60% of comments are low-risk, 30% medium, 10% high, "
            "then each equivalence class should have approximately that same breakdown. "
            "A class that is 90% high-risk violates t-Closeness.\n\n"
            "**In this tool:** the Privacy Metrics page computes the EMD between each "
            "group's risk-tier distribution and the global one. The tiers are ordinal "
            "(low < medium < high < unknown), so EMD is the L1 distance between the "
            "cumulative distributions divided by the number of tiers; the maximum is 0.75. "
            "The target t is set with a slider (0–0.75, default 0.2). Smaller t = stricter. "
            "This is a heuristic diagnostic, not a formal guarantee."
        ),
        "importance": "The strongest of the three classical privacy models for tabular data.",
    },

    {
        "term": "Differential Privacy (DP)",
        "category": "Differential Privacy",
        "short": "A mathematical guarantee that published statistics reveal almost nothing about any individual.",
        "long": (
            "Introduced by Dwork et al. (2006). Unlike k-Anonymity and friends, DP provides a "
            "formal, mathematical guarantee rather than a heuristic one.\n\n"
            "**Core idea:** a randomised mechanism M satisfies ε-DP if, for any two datasets D "
            "and D' that differ by one record, and any possible output S:\n\n"
            "```\nPr[M(D) ∈ S] ≤ eᵉ · Pr[M(D') ∈ S]\n```\n\n"
            "In plain English: the output distribution barely changes whether any specific person's "
            "data is included or not. An observer cannot tell if person X participated.\n\n"
            "**How it works in this tool:** after the LLM groups comments into themes and counts "
            "how many comments belong to each theme, DP adds random noise to those counts before "
            "publishing them. The true count is hidden behind the noise.\n\n"
            "**Key property:** DP is robust against *any* background knowledge the attacker has. "
            "Even if they know everything about every other participant, the guarantee still holds."
        ),
        "importance": "The gold standard for privacy in published statistics — mathematically provable.",
    },
    {
        "term": "ε (Epsilon) — Privacy Budget",
        "category": "Differential Privacy",
        "short": "Controls the privacy–utility tradeoff in DP: lower ε = more noise = stronger privacy.",
        "long": (
            "ε (epsilon) is the core parameter of differential privacy. It bounds how much "
            "the output can change due to one person's data.\n\n"
            "**Intuition:**\n"
            "- ε = 0 → perfect privacy, but the output is pure noise (useless)\n"
            "- ε = ∞ → no privacy, exact results published\n\n"
            "**Practical guidance for course feedback:**\n"
            "- **ε = 0.1** — very strong privacy; theme counts may be off by ±10 or more. "
            "Use when re-identification risk is high (small cohort, sensitive content).\n"
            "- **ε = 1.0** — moderate; counts typically off by ±1–3. Good default.\n"
            "- **ε = 5.0** — weak; small noise, mainly useful for demonstrating DP exists.\n"
            "- **ε = 10.0** — negligible privacy benefit.\n\n"
            "ε is also called the *privacy budget* because it can be 'spent' across multiple "
            "queries — each additional query consumes more budget."
        ),
        "importance": "The single most important parameter when configuring DP.",
    },
    {
        "term": "δ (Delta) — Failure Probability",
        "category": "Differential Privacy",
        "short": "The small probability that the DP guarantee fails completely (Gaussian mechanism only).",
        "long": (
            "Pure ε-DP (e.g. Laplace or Geometric) guarantees privacy with probability 1. The Gaussian mechanism "
            "relaxes this to (ε, δ)-DP: privacy holds with probability 1 − δ.\n\n"
            "δ should be negligibly small — a common rule of thumb is δ < 1/n² where n is the "
            "number of respondents.\n\n"
            "**Example:** for 150 comments, δ < 1/22500 ≈ 4×10⁻⁵. The default value of "
            "δ = 10⁻⁵ is conservative and appropriate for most feedback datasets.\n\n"
            "Setting δ too high (e.g. 0.1) means a 10% chance the guarantee fails entirely — "
            "this would be unacceptable in a privacy-sensitive deployment."
        ),
        "importance": "Only relevant for the Gaussian mechanism — keep it very small.",
    },
    {
        "term": "Laplace Mechanism",
        "category": "Differential Privacy",
        "short": "Adds noise drawn from a Laplace distribution to achieve pure ε-DP (used here for fractional statistics, not theme counts).",
        "long": (
            "The Laplace mechanism adds noise from `Laplace(0, Δf/ε)` to a statistic, "
            "where Δf is the sensitivity (maximum change one person can cause).\n\n"
            "**In this tool:** published theme comment counts use the discrete "
            "**Geometric** mechanism instead (pure ε-DP with integer-valued noise, the "
            "standard choice for counts). The Laplace / Gaussian selector only applies to "
            "fractional statistics in [0, 1]. The simulators on the Privacy Metrics page "
            "draw continuous Laplace/Gaussian noise for illustration only.\n\n"
            "**Properties:**\n"
            "- Pure ε-DP: no δ needed, hard guarantee\n"
            "- Heavy tails: occasionally produces large outliers (count of 5 might be reported as 15)\n"
            "- Best for: single reports, small datasets, when a hard guarantee is required\n\n"
            "**Illustration:** with ε = 1 and a true value of 5, continuous Laplace noise gives "
            "`Laplace(5, 1)` — about 63% of draws within ±1 of the true value, with "
            "occasional large excursions. The Geometric mechanism behaves similarly but "
            "returns whole numbers."
        ),
        "importance": "Default selector value for fractional statistics; theme counts use the Geometric mechanism.",
    },
    {
        "term": "Gaussian Mechanism",
        "category": "Differential Privacy",
        "short": "Adds normally-distributed noise to achieve (ε, δ)-DP — lighter tails than Laplace.",
        "long": (
            "The Gaussian mechanism adds noise from `N(0, σ²)` where σ is calibrated to the "
            "(ε, δ) budget: `σ = Δf · √(2 ln(1.25/δ)) / ε`.\n\n"
            "**Properties:**\n"
            "- (ε, δ)-DP: requires a small failure probability δ\n"
            "- Light tails: fewer extreme outliers compared to Laplace\n"
            "- Better composition: degrades more gracefully when many queries are run\n"
            "- Best for: repeated analyses on the same dataset, large datasets\n\n"
            "**When to prefer Laplace:** single report, small cohort, need a hard guarantee.\n"
            "**When to prefer Gaussian:** running many queries over time on the same respondents."
        ),
        "importance": "Better for repeated or composite analyses; requires δ > 0.",
    },
    {
        "term": "Sensitivity (Δf)",
        "category": "Differential Privacy",
        "short": "The maximum amount one person's data can change a published statistic.",
        "long": (
            "Sensitivity measures how much influence a single individual has over the query result. "
            "It determines how much noise needs to be added — higher sensitivity requires more noise.\n\n"
            "**For count queries** ('how many comments mention grading?'): adding or removing one "
            "person changes the count by at most 1. So Δf = 1.\n\n"
            "**For averages** over n people: one person can shift the average by at most range/n, "
            "so sensitivity = range/n.\n\n"
            "In this tool, Δf = 1 is correct for all theme-count queries because each respondent "
            "contributes at most one comment to any given theme."
        ),
        "importance": "Determines noise scale — must match the actual query to ensure DP holds.",
    },

    {
        "term": "NER (Named Entity Recognition)",
        "category": "Techniques",
        "short": "An ML model that identifies and classifies named entities in text.",
        "long": (
            "NER is a natural language processing task where a model scans text and labels "
            "spans as entity types: PERSON, ORG, GPE (geopolitical entity), DATE, etc.\n\n"
            "**In this tool:** the CLI defaults to the transformer spaCy model (`en_core_web_trf`); the web app uses the most accurate installed model (the container image ships `en_core_web_lg`). Detected entity types include:\n"
            "- `PERSON` — person names\n"
            "- `ORG` — organisations, companies, institutions\n"
            "- `GPE` — countries, cities, regions\n"
            "- `LOC` — locations (non-GPE: mountains, rivers)\n"
            "- `DATE` / `TIME` — temporal references\n"
            "- `EMAIL`, `PHONE`, `ID` — via supplementary regex rules\n\n"
            "spaCy labels are mapped to tool labels (PERSON → NAME, GPE/LOC → LOCATION). "
            "Detected spans are replaced with their tool label in square brackets: "
            "`[NAME]`, `[ORG]`, `[LOCATION]`, `[EMAIL]`."
        ),
        "importance": "The engine behind the Redact level — first line of PII removal.",
    },
    {
        "term": "Stylometric Analysis / Authorship Attribution",
        "category": "Techniques",
        "short": "Using writing style to identify the author of an anonymous text.",
        "long": (
            "Every writer has a stylometric fingerprint — characteristic patterns in vocabulary "
            "choice, sentence length, punctuation habits, and syntactic structure.\n\n"
            "**Example patterns:**\n"
            "- Always starting sentences with 'I think'\n"
            "- Unusually long average sentence length\n"
            "- Preference for British vs American spelling\n"
            "- Distinctive comma usage\n\n"
            "Modern ML classifiers can attribute authorship with surprising accuracy even from "
            "short texts, using just 200–500 words of known writing from the same person.\n\n"
            "**Why it matters:** redaction removes names but leaves writing style intact. "
            "If an adversary has other text from the same person (an essay, LinkedIn post, "
            "previous survey), they may match the style even after redaction.\n\n"
            "**How this tool addresses it:** the Paraphrase level uses an LLM to rewrite "
            "each comment in a neutral, generic voice, destroying the stylometric fingerprint."
        ),
        "importance": "The attack vector that redaction cannot defend against alone.",
    },
    {
        "term": "Re-identification Risk Score",
        "category": "Techniques",
        "short": "A 0–1 score estimating how likely a comment can be linked back to its author.",
        "long": (
            "Computed by combining two signals:\n\n"
            "1. **Heuristic rules** — regex patterns that detect uniqueness markers:\n"
            "   - 'I was the only…' (+0.30)\n"
            "   - Personal background details — home country, previous degree (+0.20)\n"
            "   - Employment details — job, company (+0.20)\n"
            "   - Demographic self-ID — 'as an international student' (+0.25)\n"
            "   - Small-group references (+0.15)\n"
            "   Scores are additive and clamped to 1.0.\n\n"
            "2. **LLM assessment** (optional) — the redacted comment is sent to an LLM which "
            "estimates risk from 0 to 1 based on overall context. The final score is the "
            "maximum of the heuristic and LLM scores.\n\n"
            "**Score bands:**\n"
            f"- 🟢 below {RISK_MEDIUM}: Low — no pattern of concern found; still review before sharing\n"
            f"- 🟡 {RISK_MEDIUM} to below {RISK_HIGH}: Medium — consider paraphrasing\n"
            f"- 🔴 {RISK_HIGH} and above: High — suppress or paraphrase\n\n"
            "These bands (`risk_tier`) are separate from the **risk threshold** "
            "(default 0.6), a user-adjustable cut-off: comments scoring at or above it "
            "are flagged for manual review."
        ),
        "importance": "Drives the Flag level — determines which comments need human review.",
    },
    {
        "term": "Mosaic Effect",
        "category": "Techniques",
        "short": "Re-identification from combining individually harmless pieces of information.",
        "long": (
            "The mosaic effect describes how fragments of data that are each innocuous in "
            "isolation become identifying when combined — like tiles forming a recognisable mosaic.\n\n"
            "**Classic real-world case:** AOL released 'anonymised' search logs in 2006 with "
            "user IDs replaced by numbers. Within days, reporters identified at least one "
            "searcher by name — purely from the content of the searches combined with "
            "publicly available information.\n\n"
            "**In course feedback:** a comment mentioning *(exchange student) + (from Eastern "
            "Europe) + (studies chemistry) + (works part-time)* may not name the author, but "
            "the combination may match exactly one person in the enrollment records.\n\n"
            "This is why removing names alone (redaction) is insufficient — the surrounding "
            "context constitutes a fingerprint."
        ),
        "importance": "The central argument for why k-Anonymity and QI management matter.",
    },

    {
        "term": "PROV-O",
        "category": "Provenance & Compliance",
        "short": "W3C standard for representing provenance — a machine-readable audit trail.",
        "long": (
            "PROV-O (PROV Ontology) is a W3C recommendation for expressing provenance information "
            "in RDF (Resource Description Framework). This tool serialises it as JSON-LD, embedded under the `prov_o` key of the `.prov.json` file.\n\n"
            "**What it captures for each pipeline run:**\n"
            "- SHA-256 hash of the input file (proves which file was processed)\n"
            "- Pipeline configuration (anonymisation level, model, DP settings)\n"
            "- Timestamp of the run\n"
            "- Software version and operator\n\n"
            "**Why it matters:** in a GDPR audit, you may need to prove that a specific "
            "version of the anonymisation tool processed a specific file on a specific date "
            "with specific settings. PROV-O provides this in a standardised, machine-readable format.\n\n"
            "Write it with `--provenance` (CLI) or download it from the main page, and file it alongside the anonymised output."
        ),
        "importance": "Required for demonstrable accountability under GDPR Article 5(2).",
    },
    {
        "term": "RoPA (Record of Processing Activities)",
        "category": "Provenance & Compliance",
        "short": "GDPR Article 30 document listing what personal data is processed, why, and how.",
        "long": (
            "Under GDPR Article 30, organisations processing personal data of EU residents must "
            "maintain a Record of Processing Activities. This tool generates a RoPA entry as JSON "
            "(`.ropa.json`) for each run.\n\n"
            "**Required fields:**\n"
            "- Name and contact details of the data controller\n"
            "- Purposes of processing (e.g. 'course quality improvement')\n"
            "- Categories of data subjects (e.g. 'enrolled students')\n"
            "- Categories of personal data (e.g. 'free-text course feedback')\n"
            "- Recipients of the data\n"
            "- Retention periods\n"
            "- Technical and organisational measures (this tool + anonymisation level)\n"
            "- Whether a DPIA (Data Protection Impact Assessment) is required\n\n"
            "A DPIA is recommended when data is processed at scale or involves sensitive categories."
        ),
        "importance": "Legal requirement for GDPR-compliant processing — file with your DPO.",
    },
    {
        "term": "Source Tag",
        "category": "Tool-specific",
        "short": "Provenance marker appended to comments: [[Source::Name]]",
        "long": (
            "Each comment can carry a source tag indicating which data collection activity "
            "it came from:\n\n"
            "```\n\"The lectures were very engaging.\" [[Source::Discussion Forum]]\n```\n\n"
            "**Why the tag is stripped before the LLM sees it:**\n"
            "Source tags could bias the LLM's thematic clustering — comments from a formal "
            "survey might be phrased differently, and the LLM might group by source rather "
            "than by content. Stripping them ensures grouping is purely content-driven.\n\n"
            "**Why the tag is shown in the UI:**\n"
            "Decision-makers may want to know whether a theme is driven by survey responses, "
            "informal interviews, or alumni feedback — the source provides that context without "
            "influencing the LLM's analysis."
        ),
        "importance": "Enables source-aware review without contaminating LLM analysis.",
    },
    {
        "term": "EMD (Earth Mover's Distance)",
        "category": "Statistics",
        "short": "A measure of how different two probability distributions are, accounting for category order.",
        "long": (
            "EMD (Wasserstein-1) is the minimum 'work' needed to turn one distribution into "
            "another, where moving probability mass between neighbouring categories costs "
            "one step. It is 0 only when the distributions are identical.\n\n"
            "**In t-Closeness:** each equivalence class has a distribution P of risk tiers "
            "(low < medium < high < unknown). The global distribution Q is computed across all "
            "comments. Because the tiers are ordinal, EMD is the L1 distance between the "
            "cumulative distributions divided by the number of tiers m, so the maximum is "
            "(m − 1)/m = 0.75 for four tiers.\n\n"
            "**Example:**\n"
            "- Global: 60% low, 30% medium, 10% high\n"
            "- A class that is 58% low, 32% medium, 10% high is very close (EMD ≈ 0.005)\n"
            "- A class that is 10% low, 10% medium, 80% high is far away (EMD ≈ 0.30)\n\n"
            "**Target t:** chosen by the user on the Privacy Metrics page (default 0.2)."
        ),
        "importance": "The metric used by the t-Closeness diagnostic to quantify distributional deviation.",
    },
    {
        "term": "MAE (Mean Absolute Error)",
        "category": "Statistics",
        "short": "Average absolute difference between true and noisy values — measures DP utility loss.",
        "long": (
            "In the DP noise simulator, MAE = average of |true_count − noisy_count| over "
            "many simulated draws.\n\n"
            "**Interpretation:**\n"
            "- MAE = 0.8 → on average, the published count is off by less than 1\n"
            "- MAE = 5.2 → on average, the published count is off by about 5\n\n"
            "Lower MAE = better utility (closer to true values), but also weaker privacy.\n\n"
            "The tradeoff: ε = 1.0 → Laplace MAE ≈ 1.0; ε = 0.1 → MAE ≈ 10.0."
        ),
        "importance": "Quantifies the utility cost of adding DP noise.",
    },
]

categories = sorted({t["category"] for t in TERMS})

filtered = TERMS
if search.strip():
    q = search.strip().lower()
    filtered = [
        t for t in TERMS
        if q in t["term"].lower()
        or q in t["short"].lower()
        or q in t["long"].lower()
        or q in t["category"].lower()
    ]
    if not filtered:
        st.warning(f"No terms matched '{search}'. Try a shorter keyword.")

from collections import defaultdict

by_cat: dict[str, list[dict]] = defaultdict(list)
for t in filtered:
    by_cat[t["category"]].append(t)

for cat in categories:
    if cat not in by_cat:
        continue
    st.markdown(f"## {cat}")
    for t in by_cat[cat]:
        with st.expander(f"**{t['term']}** — {t['short']}", expanded=False):
            st.markdown(t["long"])
            st.info(f"**Why it matters:** {t['importance']}")
    st.divider()

page_license_footer()
