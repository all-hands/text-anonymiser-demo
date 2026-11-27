from __future__ import annotations

from anonymizer.pipeline import ProtectionLevel

FALLBACK_SOURCE_COLOR = "#62808D"

SOURCE_COLORS = {
    "discussion forum":            "#5B9BD5",
    "suggestion box":              "#5D8972",
    "peer review round":           "#D17B58",
    "help desk log":               "#B86B8F",
}

def default_source_color(name: str) -> str:
    lower = name.lower()
    for key, color in SOURCE_COLORS.items():
        if key in lower:
            return color
    return FALLBACK_SOURCE_COLOR


SPACY_MODELS = {
    "Transformer (most accurate)": "en_core_web_trf",
    "Large (faster)":              "en_core_web_lg",
    "Medium (fastest)":            "en_core_web_md",
    "Regex only (no model)":       None,
}

REGEX_ONLY_LABEL = "Regex only (no model)"

RECOMMENDED_OLLAMA_MODELS: dict[str, dict] = {
    "gemma4:e2b":  {"params": "E2B",  "vram": "~7 GB",  "family": "Gemma 4",  "note": "Edge model, effective 2B — lightest Gemma 4"},
    "gemma4:e4b":  {"params": "E4B",  "vram": "~10 GB", "family": "Gemma 4",  "note": "Edge model, effective 4B — best quality/speed balance"},
    "gemma4:26b":  {"params": "26B",  "vram": "~18 GB", "family": "Gemma 4",  "note": "MoE (4B active) — highest quality for ≤16 GB params"},
    "llama3.2":         {"params": "3B",  "vram": "~2 GB",  "family": "Llama 3.2", "note": "Tiny, quick"},
    "llama3.1":         {"params": "8B",  "vram": "~5 GB",  "family": "Llama 3.1", "note": "Strong general-purpose, good paraphrasing"},
    "mistral":          {"params": "7B",  "vram": "~4 GB",  "family": "Mistral",   "note": "Good instruction follower"},
    "deepseek-r1:14b":  {"params": "14B", "vram": "~9 GB",  "family": "DeepSeek",  "note": "Strong reasoning, excellent paraphrasing"},
    "phi4":             {"params": "14B", "vram": "~8 GB",  "family": "Phi 4",     "note": "Small but highly capable"},
    "qwen2.5":          {"params": "7B",  "vram": "~4 GB",  "family": "Qwen 2.5",  "note": "Strong multilingual support"},
    "qwen2.5:14b":      {"params": "14B", "vram": "~9 GB",  "family": "Qwen 2.5",  "note": "Excellent multilingual and instruction following"},
}

GLINER_MODELS = {
    "NVIDIA PII":                        "nvidia/gliner-PII",
    "Knowledgator PII":                  "knowledgator/gliner-pii-base-v1.0",
    "Multilingual PII":                  "urchade/gliner_multi_pii-v1",
    "GLiNER v2.5 Small (fastest)":       "gliner-community/gliner_small-v2.5",
    "GLiNER v2.5 Medium":                "gliner-community/gliner_medium-v2.5",
    "GLiNER v2.5 Large":                 "gliner-community/gliner_large-v2.5",
    "GLiNER v2.5 XXL (most accurate)":   "gliner-community/gliner_xxl-v2.5",
    "Italian NER":                       "DeepMount00/universal_ner_ita",
    "Korean NER":                        "taeminlee/gliner_ko",
}

DETECTION_MODES = ["Strict", "Academic", "Basic (names + obvious identifiers)"]

LEVEL_CHOICES: dict[str, ProtectionLevel] = {
    "Redact": ProtectionLevel.REDACT,
    "Flag": ProtectionLevel.FLAG,
    "Paraphrase": ProtectionLevel.PARAPHRASE,
    "Aggregate": ProtectionLevel.AGGREGATE,
}

LEVEL_DESCRIPTIONS: dict[ProtectionLevel, str] = {
    ProtectionLevel.REDACT: (
            "**Redaction** — Names, emails, phone numbers, and other direct identifiers "
            "are replaced with typed placeholders like `[NAME]` or `[EMAIL]`.\n\n"
            "**Example:**  \n"
            "*Before:* `\"Sara from Springfield loved the course\"`  \n"
            "*After:* `\"[NAME] from [LOCATION] loved the course\"`\n\n"
            "⚠️ This is **risk reduction, not anonymisation**. Writing style, unusual "
            "vocabulary, and combinations of quasi-identifiers (nationality + programme "
            "+ year) can still identify the author. Use as a first layer only."
    ),
    ProtectionLevel.FLAG: (
            "**Redaction + Risk Flagging** — Redacts PII as above, then scores every "
            "comment for re-identification risk (0–1) using quasi-identifier combinations "
            "and text uniqueness.\n\n"
            "Comments at or above the risk threshold are shown for manual review — you can "
            "approve, edit, or suppress each one individually.\n\n"
            "**Example flag:** `\"As the only exchange student from [LOCATION] in the "
            "cohort...\"` → risk 0.82 (flagged — highly unique QI combination)\n\n"
            "⚠️ Still not fully anonymous — use as a human-in-the-loop triage step "
            "before sharing output."
    ),
    ProtectionLevel.PARAPHRASE: (
            "**Paraphrased Redaction** — Redacts PII, then an LLM rewrites each comment "
            "in a neutral, generic voice to remove stylometric fingerprints "
            "(unusual phrasing, sentence structure, vocabulary choices).\n\n"
            "**Example:**  \n"
            "*Before:* `\"The prof literally never gave us rubrics — shocking\"`  \n"
            "*After:* `\"Assessment criteria were not provided to students\"`\n\n"
            "⚠️ Lowers the risk that writing style identifies the author, but the "
            "rewrite can keep details the model did not recognise. Read it before "
            "sharing. Requires an LLM (local Ollama or Claude); the demo uses a "
            "built-in simulator instead."
    ),
    ProtectionLevel.AGGREGATE: (
            "**Aggregated Anonymisation** — Individual comments are never published. "
            "An LLM reads all comments and produces thematic summaries with subthemes "
            "and recommendations — the output describes patterns, not persons.\n\n"
            "**Example output:**  \n"
            "*Theme: Assessment & Grading (8 comments)*  \n"
            "*\"Several students noted an absence of clear rubrics before presentations. "
            "Feedback after graded work was limited...\"*\n\n"
            "The strongest of the four levels, but not a guarantee: the summaries "
            "are written by a model that read every comment and can repeat a "
            "distinctive detail, so read them before sharing. "
            "Can be combined with Differential Privacy: the published comment "
            "counts get calibrated ε-DP noise. The theme summaries themselves "
            "are NOT differentially private. Requires an LLM (local Ollama or "
            "Claude); the demo uses a built-in simulator instead."
    ),
}


EMBEDDING_MODEL_PATTERNS = (
    "embed", "nomic-embed", "mxbai-embed", "all-minilm",
    "snowflake-arctic-embed", "bge-", "gte-", "e5-",
)

def is_chat_model(name: str) -> bool:
    lower = name.lower()
    return not any(pat in lower for pat in EMBEDDING_MODEL_PATTERNS)
