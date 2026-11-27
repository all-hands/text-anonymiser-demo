from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Generator
from datetime import UTC, datetime

from tqdm import tqdm

from .aggregator import Aggregator, ThemeSummary  # noqa: F401 (public re-export)
from .detectors import (
    ACADEMIC_NER_LABELS,
    DEFAULT_NER_LABELS,
    STRICT_NER_LABELS,
    BaseDetector,
    CustomPatternDetector,
    GLiNERDetector,
    PhoneNumberDetector,
    PIISpan,
    RegexDetector,
    SpacyNERDetector,
)
from .dp import DPConfig
from .language import (
    detect_corpus_language,
    model_for_language,
    resolve_installed_model,
)
from .level_runners import LevelSettings, apply_level
from .llm.base import BaseLLMBackend
from .model_memory import free_detector_memory, free_llm_memory
from .paraphraser import Paraphraser, ParaphraseResult  # noqa: F401 (public re-export)
from .quasi_identifiers import (
    QuasiIdentifierScorer,
    RiskAssessment,  # noqa: F401 (public re-export)
)
from .redaction import redact_lines, redact_text
from .replacer import PIIReplacer, PseudonymAssigner, RedactionKey
from .run_types import AnonymizationStats, CorpusRun, ProtectionLevel
from .shared_detector import SharedModelDetector  # noqa: F401 (public re-export)
from .structured import CommentRecord


def default_detector_factory(
    model_spec: str,
    ner_labels: frozenset[str] | set[str],
) -> BaseDetector:
    from .run_config import parse_model_spec

    spec = parse_model_spec(model_spec)
    if spec.kind == "gliner":
        return GLiNERDetector() if spec.name is None else GLiNERDetector(model_name=spec.name)
    return SpacyNERDetector(model_name=model_spec, ner_labels=ner_labels)


class AnonymizationPipeline:
    def __init__(
        self,
        spacy_model: str | None = "en_core_web_trf",
        placeholders: dict[str, str] | None = None,
        strict: bool = False,
        academic: bool = False,
        ner_labels: frozenset[str] | set[str] | None = None,
        auto_language: bool = False,
        level: ProtectionLevel = ProtectionLevel.REDACT,
        llm: BaseLLMBackend | None = None,
        risk_threshold: float = 0.6,
        class_size: int = 30,
        dp: DPConfig | None = None,
        extra_patterns: CustomPatternDetector | None = None,
        workers: int = 1,
        gender_anonymize: bool = False,
        consistent: bool = False,
        detector_factory: Callable[[str, frozenset[str] | set[str]], BaseDetector]
        | None = None,
    ) -> None:
        self._auto_language = auto_language
        self._detected_language: str | None = None
        self._language_warnings: list[str] = []
        strict = strict or academic

        resolved_labels = (
            ner_labels
            if ner_labels is not None
            else (
                ACADEMIC_NER_LABELS if academic
                else STRICT_NER_LABELS if strict
                else DEFAULT_NER_LABELS
            )
        )

        self._detectors: list[BaseDetector] = [
            RegexDetector(strict=strict, academic=academic, gender_anonymize=gender_anonymize),
        ]
        self._phone_detector: BaseDetector | None = None
        if strict:
            try:
                self._phone_detector = PhoneNumberDetector()
            except ImportError:  # pragma: no cover - reduced dependency sets
                warnings.warn(
                    "phonenumbers is not installed: strict mode detects phone "
                    "numbers with the regexes only (install phonenumbers).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._phone_detector = None
            if self._phone_detector is not None:
                self._detectors.append(self._phone_detector)
        self._auto_language_spacy_model = spacy_model
        self._resolved_labels = resolved_labels
        self._spacy_detector_added = False
        self._lazy_detector: BaseDetector | None = None
        self._detector_factory = detector_factory or default_detector_factory
        if not auto_language and spacy_model is not None:
            self._detectors.append(self._detector_factory(spacy_model, resolved_labels))
            self._spacy_detector_added = True
        elif not auto_language:
            self._spacy_detector_added = True

        if extra_patterns is not None:
            self._detectors.append(extra_patterns)

        self._replacer = PIIReplacer(placeholders=placeholders)
        self._pseudonyms = (
            PseudonymAssigner(placeholders=placeholders) if consistent else None
        )
        self._level = level
        self._llm = llm
        self._risk_threshold = risk_threshold
        self._class_size = class_size
        self._dp = dp
        self._workers = max(1, workers)

        if level in (ProtectionLevel.PARAPHRASE, ProtectionLevel.AGGREGATE) and llm is None:
            raise ValueError(
                f"Protection level '{level.value}' requires an LLM backend.  "
                "Pass llm=OllamaBackend() or llm=ClaudeBackend()."
            )

    def reset_language(self) -> None:
        if not self._auto_language or not self._spacy_detector_added:
            return
        if self._lazy_detector is not None:
            self._detectors = [
                d for d in self._detectors if d is not self._lazy_detector
            ]
        self._lazy_detector = None
        self._detected_language = None
        self._language_warnings = []
        self._spacy_detector_added = False

    @property
    def language_warnings(self) -> list[str]:
        return list(self._language_warnings)

    def reset_pseudonyms(self) -> None:
        if self._pseudonyms is not None:
            self._pseudonyms.reset()

    @property
    def pseudonym_map(self) -> dict[str, str]:
        return self._pseudonyms.flat_map if self._pseudonyms is not None else {}

    def pseudonym_map_document(self) -> dict | None:
        return self._pseudonyms.to_document() if self._pseudonyms is not None else None

    def anonymize(self, text: str) -> str:
        # INVARIANT: With auto_language the spaCy NER detector is added lazily.
        # Make sure it is present before redacting, otherwise names leak through
        # (regex-only mode does not detect person names).
        self._ensure_spacy_detector([text])
        anonymized, _ = self._anonymize_with_spans(text)
        return anonymized

    def anonymize_lines(
        self,
        lines: list[str],
        show_progress: bool = False,
    ) -> list[str]:
        self.reset_language()
        self.reset_pseudonyms()
        self._ensure_spacy_detector(lines)
        iterable = tqdm(lines, desc="Redacting", unit="line") if show_progress else lines
        return [self.anonymize(line) for line in iterable]

    def anonymize_text(
        self,
        text: str,
        top_terms_limit: int = 10,
        llm_progress_callback: Callable[[int, int], None] | None = None,
        redaction_progress_callback: Callable[[int, int], None] | None = None,
        whitelist: frozenset[str] = frozenset(),
        build_key: bool = False,
    ) -> tuple[str, AnonymizationStats]:
        run = self.run_text(
            text,
            top_terms_limit=top_terms_limit,
            llm_progress_callback=llm_progress_callback,
            redaction_progress_callback=redaction_progress_callback,
            whitelist=whitelist,
            build_key=build_key,
        )
        return run.text, run.stats

    def run_text(
        self,
        text: str,
        top_terms_limit: int = 10,
        llm_progress_callback: Callable[[int, int], None] | None = None,
        redaction_progress_callback: Callable[[int, int], None] | None = None,
        whitelist: frozenset[str] = frozenset(),
        build_key: bool = False,
        include_original: bool = False,
    ) -> CorpusRun:
        return self._run_corpus(
            text.splitlines(),
            top_terms_limit=top_terms_limit,
            llm_progress_callback=llm_progress_callback,
            redaction_progress_callback=redaction_progress_callback,
            whitelist=whitelist,
            build_key=build_key,
            include_original=include_original,
        )

    def anonymize_file(
        self,
        input_path: str,
        output_path: str,
        show_progress: bool = False,
        top_terms_limit: int = 10,
    ) -> AnonymizationStats:
        with open(input_path, encoding="utf-8") as fh:
            raw_lines = fh.readlines()

        stripped = [line.rstrip("\n") for line in raw_lines]
        run = self._run_corpus(
            stripped, show_progress=show_progress, top_terms_limit=top_terms_limit,
        )

        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(run.text)
            if raw_lines and raw_lines[-1].endswith("\n"):
                fh.write("\n")

        return run.stats

    def anonymize_stream(
        self,
        lines: list[str],
    ) -> Generator[str, None, None]:
        if self._level in (ProtectionLevel.PARAPHRASE, ProtectionLevel.AGGREGATE):
            output_text, _ = self.anonymize_text("\n".join(lines))
            yield from output_text.splitlines()
            return

        self.reset_language()
        self.reset_pseudonyms()
        self._ensure_spacy_detector(lines)

        scorer = (
            QuasiIdentifierScorer(llm=self._llm, class_size=self._class_size)
            if self._level == ProtectionLevel.FLAG
            else None
        )

        for line in lines:
            if not line.strip():
                yield line
                continue

            redacted, _ = self._anonymize_with_spans(line)

            if scorer is not None:
                assessment = scorer.score(redacted)
                yield json.dumps({
                    "text": redacted,
                    "risk": round(assessment.score, 3),
                    "flags": assessment.flags,
                }, ensure_ascii=False)
            else:
                yield redacted

        self._free_llm_memory()

    def anonymize_structured(
        self,
        text: str,
        include_original: bool = False,
        top_terms_limit: int = 10,
    ) -> tuple[list[CommentRecord], AnonymizationStats]:
        run = self._run_corpus(
            text.splitlines(),
            top_terms_limit=top_terms_limit,
            include_original=include_original,
        )
        return run.records, run.stats

    def _ensure_spacy_detector(self, lines: list[str]) -> None:
        if self._spacy_detector_added:
            return

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lang = detect_corpus_language(lines)
            model = model_for_language(lang)
            model = resolve_installed_model(model)
        self._detected_language = lang
        self._language_warnings = [str(w.message) for w in caught]
        for w in caught:
            warnings.warn(str(w.message), w.category, stacklevel=3)
        if model is not None:
            self._lazy_detector = self._detector_factory(model, self._resolved_labels)
            self._detectors.append(self._lazy_detector)
        self._spacy_detector_added = True

    def _free_detector_memory(self) -> None:
        free_detector_memory(self._detectors)

    def _free_llm_memory(self) -> None:
        free_llm_memory(self._llm)

    def _run_corpus(
        self,
        lines: list[str],
        *,
        show_progress: bool = False,
        top_terms_limit: int = 10,
        llm_progress_callback: Callable[[int, int], None] | None = None,
        redaction_progress_callback: Callable[[int, int], None] | None = None,
        whitelist: frozenset[str] = frozenset(),
        build_key: bool = False,
        include_original: bool = False,
    ) -> CorpusRun:
        started_at = datetime.now(UTC).isoformat()
        redacted, spans, stats = self._process_lines(
            lines,
            show_progress=show_progress,
            top_terms_limit=top_terms_limit,
            progress_callback=redaction_progress_callback,
            whitelist=whitelist,
            build_key=build_key,
        )

        if self._level in (ProtectionLevel.FLAG, ProtectionLevel.PARAPHRASE, ProtectionLevel.AGGREGATE):
            self._free_detector_memory()

        text, records = self._apply_level(
            lines,
            redacted,
            spans,
            stats,
            llm_progress_callback=llm_progress_callback,
            include_original=include_original,
        )

        stats.started_at = started_at
        stats.ended_at = datetime.now(UTC).isoformat()

        self._free_llm_memory()

        return CorpusRun(text=text, records=records, stats=stats, level=self._level)

    def _apply_level(
        self,
        lines: list[str],
        redacted: list[str],
        spans: list[list[PIISpan]],
        stats: AnonymizationStats,
        *,
        llm_progress_callback: Callable[[int, int], None] | None = None,
        include_original: bool = False,
    ) -> tuple[str, list[CommentRecord]]:
        settings = LevelSettings(
            level=self._level,
            llm=self._llm,
            class_size=self._class_size,
            workers=self._workers,
            risk_threshold=self._risk_threshold,
            dp=self._dp,
        )
        return apply_level(
            settings,
            lines,
            redacted,
            spans,
            stats,
            llm_progress_callback=llm_progress_callback,
            include_original=include_original,
        )

    def _process_lines(
        self,
        lines: list[str],
        show_progress: bool = False,
        top_terms_limit: int = 10,
        progress_callback: Callable[[int, int], None] | None = None,
        whitelist: frozenset[str] = frozenset(),
        build_key: bool = False,
    ) -> tuple[list[str], list[list[PIISpan]], AnonymizationStats]:
        self._free_llm_memory()

        self.reset_language()
        self.reset_pseudonyms()
        self._ensure_spacy_detector(lines)
        return redact_lines(
            lines,
            self._detectors,
            self._replacer,
            self._pseudonyms,
            show_progress=show_progress,
            top_terms_limit=top_terms_limit,
            progress_callback=progress_callback,
            whitelist=whitelist,
            build_key=build_key,
        )

    def _anonymize_with_spans(
        self,
        text: str,
        whitelist: frozenset[str] = frozenset(),
        key: RedactionKey | None = None,
    ) -> tuple[str, list[PIISpan]]:
        return redact_text(
            text,
            self._detectors,
            self._replacer,
            self._pseudonyms,
            whitelist=whitelist,
            key=key,
        )
