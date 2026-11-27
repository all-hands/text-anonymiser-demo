from __future__ import annotations

import pandas as pd
import streamlit as st

from anonymizer.llm.claude_backend import THIRD_PARTY_API_NOTICE
from anonymizer.llm.demo_backend import DEMO_MODEL_LABEL
from anonymizer.pipeline import ProtectionLevel
from anonymizer.replacer import DEFAULT_PLACEHOLDERS
from anonymizer.run_config import RunConfig, load_custom_patterns
from app_catalogues import (
    DETECTION_MODES,
    GLINER_MODELS,
    LEVEL_CHOICES,
    LEVEL_DESCRIPTIONS,
    RECOMMENDED_OLLAMA_MODELS,
    REGEX_ONLY_LABEL,
    SPACY_MODELS,
    is_chat_model,
)
from app_settings import SidebarSettings, UIOptions, parse_whitelist


def _installed_models(cached: frozenset[str] = frozenset()) -> tuple[tuple[str, str | None], ...]:
    from anonymizer.language import is_model_installed

    installed, precomputed = [], []
    for label, m in SPACY_MODELS.items():
        if m is None:
            continue
        if is_model_installed(m):
            installed.append((label, m))
        elif f"spacy:{m}" in cached:
            precomputed.append((label + PRECOMPUTED_SUFFIX, m))
    return (*installed, *precomputed, (REGEX_ONLY_LABEL, None))


PRECOMPUTED_SUFFIX = " — precomputed, demo texts only"


def _installed_presidio_models(default: str) -> list[str]:
    from anonymizer.language import is_model_installed

    names = [default, "en_core_web_trf", "en_core_web_md"]
    return [n for i, n in enumerate(names) if n not in names[:i] and is_model_installed(n)]


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_ollama_models(base_url: str) -> tuple[list[str], list[str]]:
    try:
        import ollama as _ollama
        client = _ollama.Client(host=base_url)
        all_models = [m.model for m in client.list().models]
        chat_models = [m for m in all_models if is_chat_model(m)]
        return chat_models, all_models
    except Exception:  # noqa: BLE001
        return [], []


def _is_ollama_reachable(base_url: str) -> bool:
    try:
        import urllib.request
        req = urllib.request.Request(f"{base_url}/api/version", method="GET")
        with urllib.request.urlopen(req, timeout=2):
            return True
    except Exception:  # noqa: BLE001
        return False


def render_sidebar(
    *,
    demo_mode: bool,
    ollama_url: str,
    max_upload_mb: float,
    max_upload_bytes: int,
) -> SidebarSettings:
    with st.sidebar:
        st.title("Settings")
        level_enum = _protection_level_section()
        st.divider()
        llm_provider, ollama_model, claude_model, claude_api_key = _llm_section(
            level_enum, demo_mode, ollama_url,
        )
        workers = _performance_section(level_enum)
        risk_threshold, class_size = _flag_section(level_enum, demo_mode)
        (dp_enabled, dp_epsilon, dp_delta, dp_mechanism,
         dp_min_group) = _dp_section(level_enum)

        st.divider()
        strict, academic, gender_anonymize = _detection_mode_section()
        custom_patterns = _custom_patterns_section(max_upload_mb, max_upload_bytes)
        model_name, model_label, auto_language = _model_section(demo_mode)
        placeholders = _replacement_tokens_section()
        top_n, build_key = _report_section()
        whitelist_set = _whitelist_section()

        st.divider()
        (gen_provenance, gen_ropa, prov_institution, prov_controller_address,
         prov_dpo_contact, prov_responsible_party) = _compliance_section()

    run = RunConfig(
        model=model_name,
        auto_language=auto_language,
        strict=strict,
        academic=academic,
        placeholders=placeholders,
        custom_patterns=custom_patterns,
        gender_anonymize=gender_anonymize,
        level=level_enum,
        risk_threshold=risk_threshold,
        class_size=class_size,
        workers=workers,
        llm_provider=llm_provider,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
        claude_model=claude_model,
        claude_api_key=claude_api_key,
        demo_llm=demo_mode,
        dp_enabled=dp_enabled,
        dp_epsilon=dp_epsilon,
        dp_delta=dp_delta,
        dp_mechanism=dp_mechanism,
        dp_min_group=dp_min_group,
    )
    ui = UIOptions(
        model_label=model_label,
        top_n=top_n,
        build_key=build_key,
        whitelist=whitelist_set,
        gen_provenance=gen_provenance,
        gen_ropa=gen_ropa,
        institution=prov_institution,
        controller_address=prov_controller_address,
        dpo_contact=prov_dpo_contact,
        responsible_party=prov_responsible_party,
    )
    return SidebarSettings(run=run, ui=ui)


def _protection_level_section() -> ProtectionLevel:
    st.subheader("Protection level")
    level_label = st.radio(
        "level",
        list(LEVEL_CHOICES),
        label_visibility="collapsed",
    )
    level_enum: ProtectionLevel = LEVEL_CHOICES[level_label]
    st.info(LEVEL_DESCRIPTIONS[level_enum])
    return level_enum


def _llm_section(
    level_enum: ProtectionLevel,
    demo_mode: bool,
    ollama_url: str,
) -> tuple[str | None, str, str, str]:
    llm_needed = level_enum in (
        ProtectionLevel.FLAG, ProtectionLevel.PARAPHRASE, ProtectionLevel.AGGREGATE,
    )

    llm_provider: str | None = None
    ollama_model = "llama3.2"
    claude_model = "claude-sonnet-5-5"
    claude_api_key = ""

    if llm_needed:
        with st.expander("LLM settings", expanded=True):
            llm_provider = st.selectbox(
                "Provider",
                ["ollama"] if demo_mode else ["ollama", "claude"],
                help=(
                    "Demo mode: responses are simulated inside the app; no text "
                    "leaves it."
                    if demo_mode else
                    "**ollama** — text is sent to the Ollama server this app "
                    "is configured with (server-side setting `OLLAMA_BASE_URL`). "
                    "**claude** — Anthropic API, a third party; requires an API key."
                ),
            )
            if llm_provider == "ollama":
                ollama_model = _ollama_settings(demo_mode, ollama_url)
            else:
                st.warning(THIRD_PARTY_API_NOTICE)
                claude_model = st.text_input("Claude model", value="claude-sonnet-5-5")
                claude_api_key = st.text_input(
                    "Anthropic API key", type="password",
                    help="Or set the ANTHROPIC_API_KEY environment variable.",
                )
    return llm_provider, ollama_model, claude_model, claude_api_key


def _ollama_settings(demo_mode: bool, ollama_url: str) -> str:
    if demo_mode:
        st.caption(
            "Demo mode: LLM responses are simulated by a built-in "
            "rule-based backend; no model or server is contacted."
        )
    else:
        st.caption(f"Ollama endpoint (server-configured): `{ollama_url}`")

    if demo_mode:
        ollama_model = st.selectbox(
            "Model", [DEMO_MODEL_LABEL], disabled=True,
            help="The demo replays precomputed outputs for the bundled "
                 "sample and falls back to simple rules for other text.",
        )
    else:
        _ollama_up = _is_ollama_reachable(ollama_url)
        if _ollama_up:
            st.success("✅ Ollama is running")
        else:
            st.error(
                f"❌ **Ollama is not reachable** at `{ollama_url}`.\n\n"
                "The app does **not** start Ollama automatically — the "
                "server operator needs to start it (or fix "
                "`OLLAMA_BASE_URL`):\n\n"
                "```bash\n"
                "ollama serve\n"
                "```\n\n"
                "Or, if installed as a system service:\n\n"
                "```bash\n"
                "sudo systemctl start ollama\n"
                "```"
            )

        _available_models, _all_models = _fetch_ollama_models(ollama_url)
        _embedding_only = [m for m in _all_models if m not in _available_models]

        if _available_models:
            ollama_model = st.selectbox(
                "Ollama model",
                _available_models,
                help="Models currently **downloaded** in your local Ollama instance "
                     "that support text generation. Embedding-only models are filtered out.",
            )
            st.caption(f"📦 {len(_available_models)} chat model(s) downloaded")
            if _embedding_only:
                st.caption(
                    f"ℹ️ {len(_embedding_only)} embedding-only model(s) hidden "
                    f"({', '.join(_embedding_only)}) — these cannot be used for "
                    "paraphrasing/aggregation."
                )
        else:
            ollama_model = st.text_input(
                "Ollama model",
                value="llama3.2",
                help="Could not reach Ollama to list models — type the model name manually. "
                     "The model will be pulled automatically on first use if Ollama is running.",
            )
            if _embedding_only:
                st.warning(
                    f"⚠️ Only embedding models found ({', '.join(_embedding_only)}). "
                    "These **cannot** generate text.\n\n"
                    "Download a chat model:\n"
                    "```bash\n"
                    "ollama pull llama3.1\n"
                    "```"
                )
            elif _ollama_up:
                st.warning(
                    "No models downloaded yet. Pull one with:\n"
                    "```bash\n"
                    "ollama pull llama3.1\n"
                    "```"
                )

        with st.popover("📋 Recommended models", disabled=demo_mode):
            st.markdown("**Models recommended for paraphrasing / aggregation:**")
            st.markdown(
                "> 💡 To download a model, open a terminal and run:  \n"
                "> `ollama pull <model_name>`  \n"
                "> e.g. `ollama pull llama3.1`"
            )
            _rec_rows = []
            for tag, info in RECOMMENDED_OLLAMA_MODELS.items():
                downloaded = "✅" if tag in _all_models else "—"
                _rec_rows.append({
                    "Model": tag,
                    "Params": info["params"],
                    "VRAM": info["vram"],
                    "Family": info["family"],
                    "Downloaded": downloaded,
                    "Note": info["note"],
                })
            st.dataframe(
                pd.DataFrame(_rec_rows),
                use_container_width=True,
                hide_index=True,
            )
            st.info(
                "🌟 **Quick start:** Use `llama3.1` (8B) or `llama3.2` (3B) "
                "— both work well for paraphrasing.\n\n"
                "**Best quality:** `gemma4:e2b` (~7 GB) or `gemma4:26b` (~18 GB) "
                "— Google's latest open models (Apache 2.0). "
                "Requires Ollama ≥ 0.14 (`ollama update` or reinstall from ollama.com)."
            )
    return ollama_model


def _performance_section(level_enum: ProtectionLevel) -> int:
    workers = 1
    if level_enum in (ProtectionLevel.FLAG, ProtectionLevel.PARAPHRASE):
        with st.expander("Performance"):
            workers = st.slider(
                "Parallel LLM workers", 1, 16, 1,
                help="Number of concurrent LLM requests. "
                     "Increase for faster processing on large corpora. "
                     "Set to 1 for sequential (safest for rate-limited APIs).",
            )
    return workers


def _flag_section(level_enum: ProtectionLevel, demo_mode: bool = False) -> tuple[float, int]:
    risk_threshold = 0.6
    class_size = 30
    if level_enum == ProtectionLevel.FLAG:
        with st.expander("Risk scoring"):
            risk_threshold = st.slider(
                "Risk threshold", 0.0, 1.0, 0.6, 0.05,
                help=(
                    "Comments scoring at or above this value are flagged for manual review.\n\n"
                    "The score (0–1) estimates the probability that the comment can be "
                    "linked back to its author using quasi-identifiers (nationality, "
                    "programme, role, etc.) combined with external data.\n\n"
                    "**0.3** = flag anything moderately risky (strict)  \n"
                    "**0.6** = flag only clearly risky comments (default)  \n"
                    "**0.8** = flag only near-certain re-identification cases"
                    + (
                        "\n\n**Demo mode:** the LLM half of the score is simulated. "
                        "It is a fixed function of the number of placeholders in the "
                        "comment, min(0.15 + 0.05 × placeholders, 0.6), not a model's "
                        "judgement. The final score is the higher of this and the "
                        "heuristic score."
                        if demo_mode else ""
                    )
                ),
            )
            class_size = st.number_input(
                "Approximate class size", 5, 500, 30,
                help=(
                    "Estimated number of people who share the same quasi-identifier "
                    "profile (e.g. all students in the same cohort, year, and programme). "
                    "Only used in the LLM's risk prompt: it influences the LLM's "
                    "estimate (smaller cohorts should mean higher risk) but is not "
                    "part of the heuristic score. "
                    "Example: an MSc cohort of 30 → set to 30."
                ),
            )
    return risk_threshold, class_size


def _dp_section(
    level_enum: ProtectionLevel,
) -> tuple[bool, float, float, str, int]:
    dp_enabled = False
    dp_epsilon = 1.0
    dp_delta = 0.0
    dp_mechanism = "laplace"
    dp_min_group = 3

    if level_enum == ProtectionLevel.AGGREGATE:
        with st.expander("Differential privacy", expanded=False):
            dp_enabled = st.toggle(
                "Enable DP noise",
                help=(
                    "Differential Privacy (DP) adds calibrated random noise to the "
                    "comment counts published per theme, so that an observer cannot "
                    "determine whether any specific person contributed.\n\n"
                    "⚠️ Only the counts are protected: the theme summaries, subthemes "
                    "and recommendations are written by an LLM that read every "
                    "comment and are NOT differentially private.\n\n"
                    "Example: a theme with a true count of 5 might be reported as "
                    "4 or 7 — close enough to be useful, but not exact enough to "
                    "reveal individual presence.\n\n"
                    "Themes whose noised count falls below the minimum group size "
                    "are suppressed entirely."
                ),
            )
            if dp_enabled:
                dp_epsilon = st.slider(
                    "Privacy budget (ε)", 0.1, 10.0, 1.0, 0.1,
                    help=(
                        "Controls how much noise is added. Lower ε = more noise = stronger privacy.\n\n"
                        "**ε = 0.1** — very strong privacy; counts may be off by ±10 or more  \n"
                        "**ε = 1.0** — moderate; counts typically off by ±1–3 (default)  \n"
                        "**ε = 10.0** — weak; almost no noise, barely any protection\n\n"
                        "ε is the privacy budget per published theme count. Publishing "
                        "counts for k themes in one run jointly spends k·ε, and "
                        "re-running the same data adds up the same way — limit how "
                        "often you re-publish."
                    ),
                )
                dp_mechanism = st.selectbox(
                    "Noise mechanism",
                    ["laplace", "gaussian"],
                    help=(
                        "Theme comment counts always use the discrete Geometric "
                        "mechanism (pure ε-DP, integer-valued noise — the standard "
                        "mechanism for counts).\n\n"
                        "This choice only affects fractional statistics (values in [0, 1]) "
                        "released with DP noise; it does not change how theme counts "
                        "are noised:\n"
                        "**Laplace** — pure ε-DP, truncated to the valid [0, 1] range.\n\n"
                        "**Gaussian** — (ε,δ)-DP via the analytic Gaussian mechanism, "
                        "valid across the whole ε range; requires a δ failure probability."
                    ),
                )
                if dp_mechanism == "gaussian":
                    dp_delta = st.number_input(
                        "Delta (δ)", 1e-6, 0.1, 1e-5, format="%.1e",
                        help=(
                            "The small probability that the privacy guarantee fails entirely. "
                            "Must be greater than 0 for the Gaussian mechanism.\n\n"
                            "**Typical value:** 1/n² where n is the number of respondents. "
                            "For 150 comments: δ ≈ 4×10⁻⁵. Default 1×10⁻⁵ is conservative.\n\n"
                            "Keep δ well below 1/n to ensure meaningful protection."
                        ),
                    )
                dp_min_group = st.slider(
                    "Min group size (k-threshold)", 1, 20, 3,
                    help=(
                        "Themes whose **noised** comment count falls below this value "
                        "are suppressed entirely — replaced with a privacy notice. "
                        "The threshold is applied to the noised count, so the "
                        "suppress/publish decision never leaks the true count.\n\n"
                        "Example: with min = 3, a theme reported as only 2 comments "
                        "after noise will not appear in the output at all, preventing "
                        "the combination of a small group + a distinctive complaint "
                        "from identifying anyone.\n\n"
                        "Set to 1 to disable suppression (not recommended)."
                    ),
                )
    return dp_enabled, dp_epsilon, dp_delta, dp_mechanism, dp_min_group


def _detection_mode_section() -> tuple[bool, bool, bool]:
    st.subheader("Detection mode")
    st.caption(
        "Controls how aggressively the NER model hunts for quasi-identifiers "
        "beyond direct PII (names, emails, phones)."
    )
    det_mode = st.radio(
        "detection",
        DETECTION_MODES,
        label_visibility="collapsed",
        help=(
            "**Strict** (default) — Names, emails, IDs, initials, phone numbers, "
            "URLs, handles, organisations and locations, plus extended NER labels. "
            "Safer for sensitive cohorts; review false positives.\n\n"
            "**Academic** — Tuned for course feedback: also detects course codes, "
            "programme names, degree abbreviations and academic years. "
            "Recommended for this use case.\n\n"
            "**Basic** — Only names, emails, numeric IDs and initials. Lower "
            "false-positive rate, but phones, URLs and places are kept."
        ),
    )
    strict = det_mode != "Basic (names + obvious identifiers)"
    academic = det_mode == "Academic"

    gender_anonymize = st.toggle(
        "Gender anonymisation",
        help=(
            "Replace gendered third-person pronouns "
            "(**he, she, him, her, his, hers, himself, herself**) "
            "with `[PRONOUN]`.  Useful in small classes where gender "
            "distribution could help identify the author.\n\n"
            "First-person pronouns (I, me, my) are left untouched."
        ),
    )
    return strict, academic, gender_anonymize


def _custom_patterns_section(max_upload_mb: float, max_upload_bytes: int) -> str | None:
    with st.expander("Custom patterns (YAML)"):
        patterns_file = st.file_uploader(
            "Upload a patterns YAML file",
            type=["yaml", "yml"],
            help="Add institution-specific regex patterns or keyword lists. "
                 "Format: patterns: [{pattern: '...', label: 'NAME'}] "
                 "and/or keywords: [{text: '...', label: 'ORG'}]",
        )
        custom_patterns: str | None = None
        if patterns_file is not None:
            import yaml as _yaml
            if patterns_file.size > max_upload_bytes:
                st.error(
                    f"Patterns file is {patterns_file.size / (1024 * 1024):.1f} MB — "
                    f"over this server's {max_upload_mb:g} MB upload limit."
                )
            else:
                try:
                    patterns_text = patterns_file.read().decode("utf-8")
                    data = _yaml.safe_load(patterns_text)
                    load_custom_patterns(patterns_text)
                    st.success(
                        f"Loaded {len(data.get('patterns', []))} pattern(s) and "
                        f"{len(data.get('keywords', []))} keyword(s)."
                    )
                    custom_patterns = patterns_text
                except Exception as e:  # noqa: BLE001
                    st.error(f"Failed to parse patterns file: {e}")
    return custom_patterns


_GLINER_HELP_PII = (
    "**NVIDIA PII** and **Knowledgator PII** — models trained for personal "
    "data. Both are asked for the same eight labels: person, name, email, "
    "phone number, address, location, organization and date."
)
_GLINER_HELP_OTHER = (
    "\n\n**Multilingual PII** — Works across languages.\n\n"
    "**GLiNER v2.5** — General zero-shot models in four sizes.\n\n"
    "**Language-specific** — Italian and Korean models."
)


def _gliner_help(demo_mode: bool) -> str:
    return _GLINER_HELP_PII if demo_mode else _GLINER_HELP_PII + _GLINER_HELP_OTHER


def _model_section(demo_mode: bool = False) -> tuple[str, str, bool]:
    cached: frozenset[str] = frozenset()
    if demo_mode:
        from anonymizer.demo_cache import load_cache

        cached = frozenset(load_cache().models())
    with st.expander("Model", expanded=demo_mode):
        if demo_mode:
            st.caption(
                "Demo mode: engines marked *precomputed* replay detections computed "
                "in advance on a GPU machine for the bundled demo texts, so they answer "
                "instantly. For your own text pick an installed spaCy model or "
                "*Regex only*: they run live on this server."
            )
        auto_language = st.toggle(
            "Auto-detect language",
            help="Sample the corpus to detect its dominant language and select "
                 "the matching spaCy NER model automatically. "
                 "Requires lingua-language-detector and the relevant spaCy language pack.",
        )
        if auto_language:
            st.caption(
                "Supported: Dutch (nl), English (en), French (fr), German (de), "
                "Greek (el), Italian (it), Portuguese (pt), Spanish (es). "
                "Falls back to the best installed English model if the language is "
                "unsupported or its model is not installed."
            )
            model_name = "en_core_web_trf"
            model_label = "Auto-detect"
        else:
            import importlib.util as _ilu

            if demo_mode:
                _gliner_choices = {
                    label + PRECOMPUTED_SUFFIX: hf_id for label, hf_id in GLINER_MODELS.items()
                    if f"gliner:{hf_id}" in cached
                }
                _presidio_cached = sorted(
                    k.split(":", 1)[1] for k in cached if k.startswith("presidio:")
                )
                _presidio_available = bool(_presidio_cached)
            else:
                _gliner_choices = dict(GLINER_MODELS)
                _presidio_available = _ilu.find_spec("presidio_analyzer") is not None
            _model_types = ["spaCy NER"] + (
                ["GLiNER (zero-shot)"] if _gliner_choices else []
            ) + (
                ["Presidio (rules + spaCy)"] if _presidio_available else []
            )
            model_type = st.radio(
                "Model type",
                _model_types,
                horizontal=True,
                help="**spaCy** — Traditional NER, fast, good for names/orgs/locations.\n\n"
                     "**GLiNER** — Zero-shot NER, detects any entity type without retraining. "
                     "Here it is asked for: person, name, email, phone number, address, "
                     "location, organization and date.\n\n"
                     "**Presidio** — Microsoft's PII engine: spaCy NER plus rule/regex "
                     "recognisers (IBAN, credit card, US IDs, …) and the tool's own "
                     "phone and initials patterns. Needs the `presidio` extra.",
            )
            if model_type == "spaCy NER":
                _choices = dict(_installed_models(cached))
                _labels = list(_choices.keys())
                _live = [lb for lb in _labels if not lb.endswith(PRECOMPUTED_SUFFIX)]
                if len(_live) == 1:
                    st.caption(
                        "No spaCy model is installed, so only regex detection is "
                        "available (names, organisations and locations will not "
                        "be detected)."
                        + (" Models marked *precomputed* work on the demo texts."
                           if len(_labels) > 1 else "")
                    )
                model_label = st.selectbox(
                    "spaCy model",
                    _labels,
                    index=_labels.index(_live[0]),
                )
                model_name = _choices[model_label]
            elif model_type == "Presidio (rules + spaCy)":
                from anonymizer.presidio_backend import DEFAULT_SPACY_MODEL

                _presidio_models = (
                    _presidio_cached if demo_mode
                    else _installed_presidio_models(DEFAULT_SPACY_MODEL)
                )
                if not _presidio_models:
                    st.caption("No spaCy model is installed for Presidio.")
                presidio_model = st.selectbox(
                    "Presidio NLP model (spaCy)",
                    _presidio_models or [DEFAULT_SPACY_MODEL],
                    index=0,
                    format_func=(lambda m: m + PRECOMPUTED_SUFFIX) if demo_mode else str,
                    help="spaCy model backing Presidio's SpacyRecognizer.",
                )
                model_name = f"presidio:{presidio_model}"
                model_label = f"Presidio ({presidio_model})"
            else:
                gliner_label = st.selectbox(
                    "GLiNER model",
                    list(_gliner_choices.keys()),
                    index=0,
                    help=_gliner_help(demo_mode),
                )
                model_name = f"gliner:{_gliner_choices[gliner_label]}"
                model_label = gliner_label
    return model_name, model_label, auto_language


def _replacement_tokens_section() -> dict[str, str]:
    with st.expander("Replacement tokens", expanded=False):
        st.caption("Customise the placeholder inserted for each entity type.")
        placeholders: dict[str, str] = {}
        for label, default in DEFAULT_PLACEHOLDERS.items():
            placeholders[label] = st.text_input(label, value=default, key=f"ph_{label}")
    return placeholders


def _report_section() -> tuple[int, bool]:
    with st.expander("Report", expanded=False):
        top_n = st.slider("Top redacted terms to show", 5, 30, 10)
        build_key = st.toggle(
            "Build redaction key",
            help=(
                "Assign a unique numbered identifier to each distinct redacted word "
                "(e.g. NAME_01, NAME_02, LOCATION_01).  "
                "A key mapping identifiers back to the original words is shown in "
                "the results (expander) and can be downloaded as a timestamped "
                "JSON file. It is never written to the server logs."
            ),
        )
    return top_n, build_key


def _whitelist_section() -> frozenset[str]:
    with st.expander("Whitelist", expanded=False):
        st.caption(
            "Words listed here will **not** be redacted, even if the detector flags them. "
            "Matching is case-insensitive and exact (full word)."
        )
        enable_whitelist = st.toggle("Enable whitelist")
        whitelist_set: frozenset[str] = frozenset()
        if enable_whitelist:
            whitelist_text = st.text_area(
                "Protected words (one per line or comma-separated)",
                height=100,
                placeholder="e.g.\nSpringfield\nBA History",
                key="whitelist_input",
            )
            if whitelist_text.strip():
                whitelist_set = parse_whitelist(whitelist_text)
                st.caption(f"Protecting {len(whitelist_set)} word(s) from redaction.")
    return whitelist_set


def _compliance_section() -> tuple[bool, bool, str, str, str, str]:
    st.subheader("Provenance & compliance")
    with st.expander("PROV-O / GDPR Article 30", expanded=False):
        st.caption(
            "Generate audit sidecar files alongside the output. "
            "These document *what* was done (PROV-O) and *why* it was lawful "
            "(GDPR Article 30 RoPA)."
        )
        gen_provenance = st.toggle(
            "Generate PROV-O provenance",
            help=(
                "Produces a W3C PROV-O provenance record as JSON-LD (a `.prov.json` file). "
                "Records *what* happened: SHA-256 hash of the input, pipeline "
                "configuration, timestamp, and anonymisation level used.\n\n"
                "Useful for audit trails — you can prove later exactly which version "
                "of the tool processed which file, and what settings were active."
            ),
        )
        gen_ropa = st.toggle(
            "Generate GDPR Article 30 RoPA",
            help=(
                "Produces a Record of Processing Activities (RoPA) as required by "
                "GDPR Article 30. Documents: data controller, purpose of processing, "
                "lawful basis, categories of data subjects, recipients, retention "
                "period, and whether a DPIA is required.\n\n"
                "Required for organisations processing personal data of EU residents. "
                "Download and file with your data protection officer."
            ),
        )

        if gen_provenance or gen_ropa:
            st.markdown("**Organisation details** *(used in RoPA)*")
            prov_institution = st.text_input(
                "Institution", value="Unknown Institution",
                placeholder="e.g. Exampletown University",
            )
            prov_controller_address = st.text_input(
                "Controller address",
                placeholder="e.g. 1 University Square, Exampletown",
            )
            prov_dpo_contact = st.text_input(
                "DPO contact e-mail",
                placeholder="e.g. privacy@example.edu",
            )
            prov_responsible_party = st.text_input(
                "Responsible party (person who ran this)",
                placeholder="e.g. your.name@example.edu",
            )
        else:
            prov_institution = "Unknown Institution"
            prov_controller_address = ""
            prov_dpo_contact = ""
            prov_responsible_party = ""
    return (gen_provenance, gen_ropa, prov_institution, prov_controller_address,
            prov_dpo_contact, prov_responsible_party)
