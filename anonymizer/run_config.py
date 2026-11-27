from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from . import pipeline as _pipeline
from .detectors import BaseDetector, CustomPatternDetector
from .dp import DPConfig
from .llm.base import BaseLLMBackend
from .llm.ollama_backend import DEFAULT_OLLAMA_URL
from .pipeline import AnonymizationPipeline, ProtectionLevel
from .replacer import DEFAULT_PLACEHOLDERS

LLM_PROVIDERS: tuple[str, ...] = ("ollama", "claude")

LLM_REQUIRED_LEVELS: frozenset[ProtectionLevel] = frozenset(
    {ProtectionLevel.PARAPHRASE, ProtectionLevel.AGGREGATE}
)

DetectorFactory = Callable[[str, frozenset[str] | set[str]], BaseDetector]


@dataclass(frozen=True)
class ModelSpec:
    kind: Literal["spacy", "gliner", "presidio"]
    name: str | None


def parse_model_spec(spec: str) -> ModelSpec:
    if spec.startswith("gliner:"):
        return ModelSpec("gliner", spec.split(":", 1)[1])
    if spec == "gliner_pii":
        return ModelSpec("gliner", None)
    if spec == "presidio" or spec.startswith("presidio:"):
        model = spec.split(":", 1)[1] if ":" in spec else ""
        return ModelSpec("presidio", model or None)
    return ModelSpec("spacy", spec)


def build_detector_factory(model_spec: str, ner_labels: frozenset[str] | set[str]) -> BaseDetector:
    spec = parse_model_spec(model_spec)
    if spec.kind == "presidio":
        from .presidio_backend import PresidioDetector

        return PresidioDetector(spacy_model=spec.name)
    return _pipeline.default_detector_factory(model_spec, ner_labels)


@dataclass(frozen=True)
class RunConfig:
    model: str | None = "en_core_web_trf"
    auto_language: bool = False
    strict: bool = True
    academic: bool = False
    ner_labels: frozenset[str] | None = None
    custom_patterns: str | None = None
    gender_anonymize: bool = False
    placeholders: Mapping[str, str] | tuple[tuple[str, str], ...] = field(
        default_factory=lambda: tuple(sorted(DEFAULT_PLACEHOLDERS.items()))
    )

    level: ProtectionLevel | str = ProtectionLevel.REDACT
    risk_threshold: float = 0.6
    class_size: int = 30
    workers: int = 1
    consistent: bool = False

    llm_provider: str | None = None
    ollama_model: str = "llama3.1"
    ollama_url: str = DEFAULT_OLLAMA_URL
    claude_model: str = "claude-sonnet-5-5"
    claude_api_key: str = field(default="", repr=False)
    demo_llm: bool = False

    dp_enabled: bool = False
    dp_epsilon: float = 1.0
    dp_delta: float = 0.0
    dp_mechanism: str = "laplace"
    dp_min_group: int = 3
    dp_seed: int | None = None

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "level", ProtectionLevel(self.level))
        if self.ner_labels is not None:
            set_(self, "ner_labels", frozenset(self.ner_labels))
        set_(
            self,
            "placeholders",
            tuple(sorted(dict(self.placeholders).items())),
        )
        if self.academic or self.ner_labels is not None:
            set_(self, "strict", True)

        if self.llm_provider is not None and self.llm_provider not in LLM_PROVIDERS:
            raise ValueError(
                f"unknown LLM provider {self.llm_provider!r}; "
                f"expected one of {', '.join(LLM_PROVIDERS)}"
            )
        if self.level in LLM_REQUIRED_LEVELS and self.llm_provider is None:
            raise ValueError(
                f"Protection level '{self.level.value}' requires an LLM provider "
                f"({' or '.join(LLM_PROVIDERS)})."
            )

    @property
    def placeholder_map(self) -> dict[str, str]:
        return dict(self.placeholders)

    @property
    def llm_in_use(self) -> bool:
        if self.level in LLM_REQUIRED_LEVELS:
            return True
        return self.level == ProtectionLevel.FLAG and self.llm_provider is not None

    @property
    def uses_third_party_llm(self) -> bool:
        return self.llm_in_use and self.llm_provider == "claude"

    @property
    def dp_config(self) -> DPConfig | None:
        if not (self.dp_enabled and self.level == ProtectionLevel.AGGREGATE):
            return None
        return DPConfig(
            epsilon=self.dp_epsilon,
            delta=self.dp_delta,
            mechanism=self.dp_mechanism,
            min_group_size=self.dp_min_group,
            seed=self.dp_seed,
        )


def load_custom_patterns(text: str) -> CustomPatternDetector:
    import yaml

    data = yaml.safe_load(text) or {}
    return CustomPatternDetector(
        patterns=data.get("patterns", []),
        keywords=data.get("keywords", []),
    )


def build_llm(cfg: RunConfig) -> BaseLLMBackend | None:
    if not cfg.llm_in_use:
        return None
    if cfg.llm_provider == "claude":
        from .llm.claude_backend import ClaudeBackend

        return ClaudeBackend(model=cfg.claude_model, api_key=cfg.claude_api_key or None)
    if cfg.demo_llm:
        from .llm.demo_backend import DemoBackend

        return DemoBackend()
    from .llm.ollama_backend import OllamaBackend

    return OllamaBackend(model=cfg.ollama_model, base_url=cfg.ollama_url)


def build_pipeline(
    cfg: RunConfig,
    detector_factory: DetectorFactory | None = None,
) -> AnonymizationPipeline:
    extra_patterns = (
        load_custom_patterns(cfg.custom_patterns) if cfg.custom_patterns is not None else None
    )
    return AnonymizationPipeline(
        spacy_model=cfg.model,
        placeholders=cfg.placeholder_map,
        strict=cfg.strict,
        academic=cfg.academic,
        ner_labels=cfg.ner_labels,
        auto_language=cfg.auto_language,
        level=cfg.level,
        llm=build_llm(cfg),
        risk_threshold=cfg.risk_threshold,
        class_size=cfg.class_size,
        dp=cfg.dp_config,
        extra_patterns=extra_patterns,
        workers=cfg.workers,
        gender_anonymize=cfg.gender_anonymize,
        consistent=cfg.consistent,
        detector_factory=detector_factory or build_detector_factory,
    )
