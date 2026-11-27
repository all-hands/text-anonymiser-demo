from __future__ import annotations

import itertools
import json
import os
import re
import time
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from .base import BaseLLMBackend

DEMO_ENV_VAR = "TEXT_ANONYMISER_DEMO"
DELAY_ENV_VAR = "TEXT_ANONYMISER_DEMO_DELAY"
DEFAULT_DELAY = 0.3

DEMO_MODEL_LABEL = "llama3.1:8b (demo)"

SAMPLE_ENV_VAR = "TEXT_ANONYMISER_DEMO_SAMPLE"
_BUNDLED_DIR = Path(__file__).resolve().parents[2] / "demo"
_PARAPHRASES_FILE = "paraphrases.json"
_AGGREGATE_FILE = "aggregate.json"

MATCH_THRESHOLD = 0.5
_MATCH_MARGIN = 0.15
AGGREGATE_MIN_MATCH = 1.0


DEMO_MARKER = "DEMO_MODE"
_ON = {"1", "true", "yes", "on"}
_OFF = {"0", "false", "no", "off"}


def _marker_paths() -> tuple[Path, Path]:
    return (Path(__file__).resolve().parents[2] / DEMO_MARKER, Path.cwd() / DEMO_MARKER)


def is_demo_mode() -> bool:
    value = os.environ.get(DEMO_ENV_VAR, "").strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    return any(p.is_file() for p in _marker_paths())


_SUBSTITUTIONS: dict[str, str] = {
    "really": "particularly",
    "very": "notably",
    "great": "strong",
    "good": "solid",
    "bad": "weak",
    "awesome": "excellent",
    "amazing": "excellent",
    "super": "highly",
    "a lot": "considerably",
    "lots": "many",
    "kind of": "somewhat",
    "sort of": "somewhat",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "won't": "will not",
    "wasn't": "was not",
    "isn't": "is not",
    "it's": "it is",
    "i'm": "I am",
    "i've": "I have",
    "thanks": "thank you",
    "stuff": "material",
    "get": "obtain",
}
_FILLER_PREFIX = re.compile(
    r"^(honestly|basically|actually|personally|frankly|well|so|overall|like),?\s+",
    re.IGNORECASE,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PLACEHOLDER = re.compile(r"(\[[A-Za-z_0-9]+\])")
_SUB_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_SUBSTITUTIONS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_NO_SWAP_START = re.compile(
    r"^(this|that|these|those|it|they|he|she|however|but|and|also|so|because|"
    r"therefore|moreover|additionally|thus)\b",
    re.IGNORECASE,
)

_THEMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Teaching and Lecturers", ("lecture", "lecturer", "teacher", "professor", "instructor", "explain", "teaching")),
    ("Assessment and Grading", ("exam", "grade", "grading", "assignment", "deadline", "rubric", "test", "feedback")),
    ("Course Content and Structure", ("content", "material", "topic", "syllabus", "curriculum", "pace", "workload", "slides")),
    ("Organisation and Communication", ("schedule", "organi", "email", "communication", "announcement", "timetable", "room")),
    ("Practical Work and Projects", ("project", "lab", "practical", "group", "hands-on", "tutorial", "exercise")),
    ("Support and Resources", ("support", "help", "resource", "library", "online", "platform", "software", "tool")),
)
_FALLBACK_THEME = "General Feedback"
_NUMBERED = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def _match_case(src: str, repl: str) -> str:
    return repl[:1].upper() + repl[1:] if src[:1].isupper() else repl


def _rewrite_segment(text: str) -> str:
    return _SUB_RE.sub(lambda m: _match_case(m.group(0), _SUBSTITUTIONS[m.group(0).lower()]), text)


def _rewrite_sentence(sentence: str) -> str:
    sentence = _FILLER_PREFIX.sub("", sentence.strip())
    parts = _PLACEHOLDER.split(sentence)
    out = "".join(p if _PLACEHOLDER.fullmatch(p) else _rewrite_segment(p) for p in parts)
    return out[:1].upper() + out[1:] if out else out


def paraphrase_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return text
    sentences = [_rewrite_sentence(s) for s in _SENT_SPLIT.split(stripped) if s.strip()]
    if len(sentences) >= 3 and not _NO_SWAP_START.match(sentences[-1]):
        sentences[-2], sentences[-1] = sentences[-1], sentences[-2]
    return " ".join(sentences)


_BRACKETS = re.compile(r"\[[^\]\n]{1,40}\]")


def _shingles(text: str) -> frozenset[tuple[str, str]]:
    words = re.findall(r"[^\W\d_]+", _BRACKETS.sub(" ", text).lower())
    if len(words) < 2:
        return frozenset((w, "") for w in words)
    return frozenset(itertools.pairwise(words))


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W\d_]+", _BRACKETS.sub(" ", text).lower()))


class _Corpus:
    def __init__(self, lines: list[str], paraphrases: list[str], aggregate: dict) -> None:
        self.paraphrases = paraphrases
        self.aggregate = aggregate
        self.shingles = [_shingles(line) for line in lines]
        self.words = [_words(line) for line in lines]

    def match(self, text: str) -> int | None:
        mine = _shingles(text)
        if not mine:
            return None
        scores = sorted(
            (
                (2 * len(mine & sh) / (len(mine) + len(sh)), i)
                for i, sh in enumerate(self.shingles)
                if sh
            ),
            reverse=True,
        )
        if not scores or scores[0][0] < MATCH_THRESHOLD:
            return None
        if len(scores) > 1 and scores[0][0] - scores[1][0] < _MATCH_MARGIN:
            return None
        best = scores[0][1]
        if not _words(text) <= self.words[best]:
            return None
        return best


def _sample_path() -> Path:
    override = os.environ.get(SAMPLE_ENV_VAR)
    if override:
        return Path(override)
    bundled = _BUNDLED_DIR / "sample_comments.txt"
    if not bundled.is_file():
        cwd_sample = Path.cwd() / "demo" / "sample_comments.txt"
        if cwd_sample.is_file():
            return cwd_sample
    return bundled


def sample_path() -> Path:
    return _sample_path()


@lru_cache(maxsize=8)
def _load_corpus(sample: str) -> _Corpus | None:
    path = Path(sample)
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        paraphrases = json.loads((path.parent / _PARAPHRASES_FILE).read_text(encoding="utf-8"))
        aggregate = json.loads((path.parent / _AGGREGATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(paraphrases, list)
        or len(paraphrases) != len(lines)
        or not all(isinstance(p, str) and p.strip() for p in paraphrases)
        or not isinstance(aggregate, dict)
        or not isinstance(aggregate.get("themes"), list)
    ):
        return None
    return _Corpus(lines, paraphrases, aggregate)


def _corpus() -> _Corpus | None:
    return _load_corpus(str(_sample_path()))


def _precomputed_themes(comments: list[tuple[int, str]]) -> dict | None:
    corpus = _corpus()
    if corpus is None or not comments:
        return None
    mapping: dict[int, list[int]] = {}
    matched = 0
    for idx, text in comments:
        hit = corpus.match(text)
        if hit is not None:
            matched += 1
            mapping.setdefault(hit + 1, []).append(idx)
    if matched / len(comments) < AGGREGATE_MIN_MATCH:
        return None
    if len(mapping) < len(corpus.shingles):
        return None

    def remap(indices: list[int]) -> list[int]:
        return sorted({j for i in indices for j in mapping.get(i, ())})

    themes = []
    for theme in corpus.aggregate["themes"]:
        idxs = remap(theme.get("source_indices", []))
        if not idxs:
            continue
        subs = []
        for sub in theme.get("subthemes", []):
            sub_idxs = remap(sub.get("source_indices", []))
            if sub_idxs:
                subs.append({**sub, "source_indices": sub_idxs})
        themes.append({
            **theme,
            "subthemes": subs,
            "comment_count": len(idxs),
            "source_indices": idxs,
        })
    return {"themes": themes} if themes else None


class DemoBackend(BaseLLMBackend):
    def __init__(self, delay: float | None = None) -> None:
        if delay is None:
            try:
                delay = float(os.environ.get(DELAY_ENV_VAR, DEFAULT_DELAY))
            except ValueError:
                delay = DEFAULT_DELAY
        self._delay = max(0.0, delay)

    def _pause(self) -> None:
        if self._delay:
            time.sleep(self._delay)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        from ..quasi_identifiers import LLM_RISK_SYSTEM_PROMPT

        self._pause()
        if system_prompt == LLM_RISK_SYSTEM_PROMPT:
            return self._risk_score(user_prompt)
        corpus = _corpus()
        hit = corpus.match(user_prompt) if corpus else None
        if corpus is not None and hit is not None:
            return corpus.paraphrases[hit]
        return paraphrase_text(user_prompt)

    @staticmethod
    def _risk_score(comment: str) -> str:
        n = len(_PLACEHOLDER.findall(comment))
        return f"{min(0.15 + 0.05 * n, 0.6):.2f}"

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, object],
    ) -> str:
        self._pause()
        comments: list[tuple[int, str]] = []
        for line in user_prompt.splitlines():
            m = _NUMBERED.match(line)
            if m:
                comments.append((int(m.group(1)), m.group(2)))

        precomputed = _precomputed_themes(comments)
        if precomputed is not None:
            return json.dumps(precomputed)

        grouped: dict[str, list[int]] = {}
        sub_hits: dict[str, dict[str, list[int]]] = {}
        for idx, text in comments:
            low = text.lower()
            best, best_hits = _FALLBACK_THEME, ()
            for name, kws in _THEMES:
                hits = tuple(k for k in kws if k in low)
                if len(hits) > len(best_hits):
                    best, best_hits = name, hits
            grouped.setdefault(best, []).append(idx)
            for k in best_hits[:2]:
                sub_hits.setdefault(best, {}).setdefault(k, []).append(idx)

        order = [n for n, _ in _THEMES] + [_FALLBACK_THEME]
        themes = []
        for name in order:
            idxs = grouped.get(name)
            if not idxs:
                continue
            themes.append({
                "name": name,
                "summary": (
                    f"Comments in this group touch on {name.lower()}. This "
                    "summary was generated by the demo simulator, not a "
                    "language model; read the source comments for the points "
                    "raised."
                ),
                "subthemes": [
                    {"name": f"Mentions of '{k}'", "source_indices": v}
                    for k, v in sorted(sub_hits.get(name, {}).items())
                ],
                "recommendations": [
                    "Review the individual points raised and decide which to act on first.",
                ],
                "comment_count": len(idxs),
                "source_indices": idxs,
            })
        if not themes:
            themes.append({
                "name": _FALLBACK_THEME,
                "summary": "No comments could be grouped by the demo simulator.",
                "subthemes": [],
                "recommendations": [],
                "comment_count": 0,
                "source_indices": [],
            })
        return json.dumps({"themes": themes})
