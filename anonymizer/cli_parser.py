from __future__ import annotations

import argparse

from .compliance import add_compliance_arguments
from .detectors import SPACY_LABEL_MAP
from .llm.ollama_backend import DEFAULT_OLLAMA_URL
from .replacer import DEFAULT_PLACEHOLDERS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anonymize",
        description="Multi-level privacy protection for plain-text comment files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    io = parser.add_argument_group("I/O")
    io.add_argument("--input",  "-i", required=True, metavar="PATH",
                    help="Input text file (one comment per line).")
    io.add_argument("--output", "-o", required=True, metavar="PATH",
                    help="Path for the output file.")

    lvl = parser.add_argument_group("Protection level")
    lvl.add_argument(
        "--level", "-l",
        choices=["redact", "flag", "paraphrase", "aggregate"],
        default="redact",
        help=(
            "Protection level.  "
            "redact=PII tokens replaced; "
            "flag=redact + risk scores; "
            "paraphrase=redact + LLM rewrite; "
            "aggregate=LLM themed summaries."
        ),
    )
    lvl.add_argument(
        "--risk-threshold", type=float, default=0.6, metavar="FLOAT",
        help="Risk score at or above which a comment is flagged (flag level).",
    )
    lvl.add_argument(
        "--class-size", type=int, default=30, metavar="N",
        help="Approximate class size; only passed to the LLM risk prompt, so it "
             "influences the LLM's estimate, not the heuristic score.",
    )

    llm_grp = parser.add_argument_group("LLM (for flag/paraphrase/aggregate levels)")
    llm_grp.add_argument(
        "--llm-provider",
        choices=["ollama", "claude"],
        default="ollama",
        help="LLM backend to use.",
    )
    llm_grp.add_argument(
        "--ollama-model", default="llama3.1", metavar="MODEL",
        help="Ollama model tag.",
    )
    llm_grp.add_argument(
        "--ollama-url", default=DEFAULT_OLLAMA_URL, metavar="URL",
        help="Ollama server URL.",
    )
    llm_grp.add_argument(
        "--claude-model", default="claude-sonnet-5-5", metavar="MODEL",
        help="Anthropic Claude model identifier.",
    )

    dp_grp = parser.add_argument_group("Differential privacy (aggregate level)")
    dp_grp.add_argument(
        "--dp", action="store_true",
        help=(
            "Add ε-DP noise to the published theme comment COUNTS (Geometric "
            "mechanism). Only the counts are differentially private; the LLM "
            "theme summaries are not."
        ),
    )
    dp_grp.add_argument(
        "--epsilon", type=float, default=1.0, metavar="FLOAT",
        help=(
            "Privacy budget ε per published count (k counts cost k·ε in "
            "total). Lower = stronger privacy, more noise."
        ),
    )
    dp_grp.add_argument(
        "--delta", type=float, default=0.0, metavar="FLOAT",
        help="Failure probability δ.  Set > 0 for Gaussian mechanism.",
    )
    dp_grp.add_argument(
        "--dp-mechanism", choices=["laplace", "gaussian"], default="laplace",
        help="Mechanism for fractional (0-1) statistics only: laplace (pure ε-DP) or "
             "gaussian ((ε,δ)-DP). Theme counts always use the Geometric mechanism.",
    )
    dp_grp.add_argument(
        "--min-group-size", type=int, default=3, metavar="N",
        help="Suppress themes whose NOISED count is below N.",
    )
    dp_grp.add_argument(
        "--dp-seed", type=int, default=None, metavar="INT",
        help="RNG seed for reproducible DP noise.",
    )

    det = parser.add_argument_group("Detection")
    det.add_argument("--model", default="en_core_web_trf", metavar="MODEL",
                     help=(
                         "spaCy model for NER, 'gliner:<hf-model-id>' for the "
                         "GLiNER zero-shot detector, or 'presidio[:SPACY_MODEL]' "
                         "for the optional Presidio backend (rules + spaCy NER; "
                         "defaults to en_core_web_lg; requires the presidio extra)."
                     ))
    det.add_argument("--no-ner", action="store_true",
                     help="Disable spaCy NER; use regex patterns only.")
    det.add_argument("--auto-language", action="store_true",
                     help="Detect corpus language and select the matching spaCy "
                          "model automatically. Requires lingua-language-detector.")
    det.add_argument("--patterns-file", metavar="YAML",
                     help="Path to a YAML file with custom regex patterns / "
                          "keyword lists for institution-specific PII detection.")

    mode = det.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true",
                      help="Extended NER labels + regex patterns (the default).")
    mode.add_argument("--basic", action="store_true",
                      help="Narrow mode: PERSON, email, numeric IDs and initials only.")
    mode.add_argument("--academic", action="store_true",
                      help="All --strict patterns plus academic-specific detection.")
    mode.add_argument("--entities", metavar="LABELS",
                      help=(
                          "Comma-separated spaCy entity labels "
                          f"(supported: {', '.join(sorted(SPACY_LABEL_MAP))})."
                      ))

    ph = parser.add_argument_group("Replacement tokens")
    for label, default in DEFAULT_PLACEHOLDERS.items():
        ph.add_argument(
            f"--{label.lower()}-placeholder", default=default, metavar="TOKEN",
            help=f"Token substituted for {label} entities.",
        )

    pseudo = parser.add_argument_group("Consistent pseudonyms")
    pseudo.add_argument(
        "--consistent", action="store_true",
        help="Number PII consistently across the corpus: the same person or "
             "string gets the same [NAME_1]-style token in every comment "
             "(case-insensitive; a surname-only mention links to the full "
             "name already seen; Dutch tussenvoegsels de/van/het/den/der are "
             "handled, so 'de Vries' matches 'Jan de Vries').",
    )
    pseudo.add_argument(
        "--save-map", metavar="PATH",
        help="Write the reversible pseudonym→original map to PATH.  Implies "
             "--consistent.  Plaintext JSON is written chmod 0600 with a "
             "console warning (it holds the ORIGINAL PII); pass "
             "--map-password to encrypt it instead.",
    )
    pseudo.add_argument(
        "--map-password", metavar="PW", nargs="?", const="", default=None,
        help="Password for encrypting the --save-map output.  Given without "
             "a value, the password is prompted for (hidden input) so it "
             "never lands in shell history.  Uses a stdlib scrypt + HMAC "
             "stream construction — obfuscation-grade, not a hardened vault.",
    )

    out = parser.add_argument_group("Output & report")
    out.add_argument("--top", type=int, default=10, metavar="N",
                     help="Number of top redacted terms to show (with --show-terms).")
    out.add_argument(
        "--show-terms", action="store_true",
        help="Print the most frequently redacted terms to the console. These "
             "are the ORIGINAL PII strings (names, emails, …); off by default "
             "so a normal run never echoes recovered PII to the terminal.",
    )
    out.add_argument(
        "--output-format", choices=["text", "json"], default="text",
        metavar="{text,json}",
        help="Output format. 'json' writes structured per-comment records "
             "instead of plain text (output file gets a .json suffix).",
    )
    out.add_argument(
        "--include-original", action="store_true",
        help="Include the original pre-anonymisation text in JSON output.",
    )
    out.add_argument(
        "--stream", action="store_true",
        help="Stream output to stdout line-by-line as each line is processed "
             "(REDACT / FLAG only). The redacted text is not written to a file; "
             "with -o, the provenance sidecars are written beside that path.",
    )

    perf = parser.add_argument_group("Performance")
    perf.add_argument(
        "--workers", type=int, default=1, metavar="N",
        help="Number of concurrent LLM requests for batch operations "
             "(FLAG / PARAPHRASE levels). Default 1 = sequential.",
    )

    add_compliance_arguments(parser)

    return parser
