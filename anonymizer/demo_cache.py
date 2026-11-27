from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .detectors import (
    ACADEMIC_NER_LABELS,
    DEFAULT_NER_LABELS,
    STRICT_NER_LABELS,
    BaseDetector,
    PIISpan,
)

FORMAT = 1
_ROOT = Path(__file__).resolve().parents[1]
CACHE_RELPATH = Path("demo") / "precomputed" / "ner_spans.json"
SETS_INDEX_RELPATH = Path("demo") / "sets" / "index.json"
DETECTOR_SOURCES = ("anonymizer/detectors.py", "anonymizer/presidio_backend.py")


class UncachedTextError(RuntimeError): ...


def _resolve(rel: Path) -> Path:
    bundled = _ROOT / rel
    if not bundled.exists() and (Path.cwd() / rel).exists():
        return Path.cwd() / rel
    return bundled


def demo_dir() -> Path:
    return _resolve(SETS_INDEX_RELPATH).parent.parent


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def ner_labels_for(strict: bool, academic: bool) -> frozenset[str]:
    if academic:
        return ACADEMIC_NER_LABELS
    return STRICT_NER_LABELS if strict else DEFAULT_NER_LABELS


def engine_key(model_spec: str, ner_labels: Iterable[str]) -> str:
    from .run_config import parse_model_spec

    spec = parse_model_spec(model_spec)
    key = f"{spec.kind}:{spec.name or ''}"
    if spec.kind == "spacy":
        key += "|" + ",".join(sorted(ner_labels))
    return key


def model_key(model_spec: str) -> str:
    return engine_key(model_spec, ()).split("|", 1)[0]


def runs_live(model_spec: str) -> bool:
    from .language import is_model_installed
    from .run_config import parse_model_spec

    spec = parse_model_spec(model_spec)
    return spec.kind == "spacy" and spec.name is not None and is_model_installed(spec.name)


def demo_sets() -> list[dict]:
    index = _resolve(SETS_INDEX_RELPATH)
    try:
        sets = json.loads(index.read_text(encoding="utf-8"))["sets"]
    except (OSError, ValueError, KeyError):
        return []
    base = index.parent.parent
    return [{**s, "path": str(base / s["file"])} for s in sets]


def corpus_lines(sets: list[dict] | None = None) -> list[str]:
    from .ingest import read_document

    lines: list[str] = []
    for s in sets if sets is not None else demo_sets():
        raw = read_document(Path(s["path"]).read_bytes(), Path(s["path"]).name)
        lines.extend(ln for ln in raw.splitlines() if ln.strip())
    return lines


def corpus_sha256(sets: list[dict] | None = None) -> str:
    h = hashlib.sha256()
    for s in sets if sets is not None else demo_sets():
        h.update(s["file"].encode("utf-8") + b"\0")
        h.update(Path(s["path"]).read_bytes() + b"\0")
    return h.hexdigest()


def code_shape(source: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and _is_constant(body[0], str):
                body = body[1:]
            body = [stmt for stmt in body if not _is_constant(stmt, type(...))]
            node.body = body or [ast.Pass()]
    return _shape(tree)


def _is_constant(stmt: ast.stmt, kind: type) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) \
        and isinstance(stmt.value.value, kind)


# INVARIANT: frozen. The fields of each node type on Python 3.12, the oldest
# interpreter requires-python allows; the demo cache stamp hashes them.
_BASE_FIELDS = {name: tuple(fields.split()) for name, fields in (
    line.split(":") for line in """
Module: body type_ignores
Interactive: body
Expression: body
FunctionType: argtypes returns
FunctionDef: name args body decorator_list returns type_comment type_params
AsyncFunctionDef: name args body decorator_list returns type_comment type_params
ClassDef: name bases keywords body decorator_list type_params
Return: value
Delete: targets
Assign: targets value type_comment
TypeAlias: name type_params value
AugAssign: target op value
AnnAssign: target annotation value simple
For: target iter body orelse type_comment
AsyncFor: target iter body orelse type_comment
While: test body orelse
If: test body orelse
With: items body type_comment
AsyncWith: items body type_comment
Match: subject cases
Raise: exc cause
Try: body handlers orelse finalbody
TryStar: body handlers orelse finalbody
Assert: test msg
Import: names
ImportFrom: module names level
Global: names
Nonlocal: names
Expr: value
BoolOp: op values
NamedExpr: target value
BinOp: left op right
UnaryOp: op operand
Lambda: args body
IfExp: test body orelse
Dict: keys values
Set: elts
ListComp: elt generators
SetComp: elt generators
DictComp: key value generators
GeneratorExp: elt generators
Await: value
Yield: value
YieldFrom: value
Compare: left ops comparators
Call: func args keywords
FormattedValue: value conversion format_spec
JoinedStr: values
Constant: value kind
Attribute: value attr ctx
Subscript: value slice ctx
Starred: value ctx
Name: id ctx
List: elts ctx
Tuple: elts ctx
Slice: lower upper step
comprehension: target iter ifs is_async
ExceptHandler: type name body
arguments: posonlyargs args vararg kwonlyargs kw_defaults kwarg defaults
arg: arg annotation type_comment
keyword: arg value
alias: name asname
withitem: context_expr optional_vars
match_case: pattern guard body
MatchValue: value
MatchSingleton: value
MatchSequence: patterns
MatchMapping: keys patterns rest
MatchClass: cls patterns kwd_attrs kwd_patterns
MatchStar: name
MatchAs: pattern name
MatchOr: patterns
TypeIgnore: lineno tag
TypeVar: name bound
ParamSpec: name
TypeVarTuple: name
""".strip().splitlines())}


def _shape_fields(node: ast.AST) -> list[str]:
    base = _BASE_FIELDS.get(type(node).__name__, ())
    added = [name for name in node._fields if name not in base and not _is_unset(getattr(node, name, None))]
    return [*base, *added]


def _is_unset(value: object) -> bool:
    return not isinstance(value, ast.AST) and not value


def _shape(node: object) -> str:
    if isinstance(node, ast.AST):
        fields = ", ".join(f"{name}={_shape(getattr(node, name, None))}" for name in _shape_fields(node))
        return f"{type(node).__name__}({fields})"
    if isinstance(node, list):
        return "[" + ", ".join(_shape(item) for item in node) + "]"
    return repr(node)


def detector_code_sha256(root: Path = _ROOT) -> str:
    h = hashlib.sha256()
    for rel in DETECTOR_SOURCES:
        path = root / rel
        h.update(rel.encode("utf-8") + b"\0")
        h.update((code_shape(path.read_text(encoding="utf-8")) if path.is_file() else "").encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class NerCache:
    meta: dict
    engines: dict[str, dict]

    def spans(self, engine: str, text: str) -> list[PIISpan] | None:
        entry = self.engines.get(engine)
        if entry is None:
            return None
        raw = entry["spans"].get(text_key(text))
        if raw is None:
            return None
        return [PIISpan(int(s), int(e), str(label)) for s, e, label in raw]

    def coverage(self, engine: str, lines: Iterable[str]) -> tuple[int, int]:
        spans = self.engines.get(engine, {}).get("spans", {})
        todo = [ln for ln in lines if ln.strip()]
        return sum(text_key(ln) in spans for ln in todo), len(todo)

    def models(self) -> set[str]:
        return {k.split("|", 1)[0] for k in self.engines}

    def info(self, engine: str) -> dict:
        return dict(self.engines.get(engine, {}).get("info", {}))


EMPTY = NerCache(meta={}, engines={})


@lru_cache(maxsize=4)
def _load(path: str) -> NerCache:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return EMPTY
    if doc.get("format") != FORMAT or not isinstance(doc.get("engines"), dict):
        return EMPTY
    return NerCache(meta=doc.get("meta", {}), engines=doc["engines"])


def load_cache(path: Path | None = None) -> NerCache:
    return _load(str(path or _resolve(CACHE_RELPATH)))


class ReplayDetector(BaseDetector):
    def __init__(
        self,
        cache: NerCache,
        engine: str,
        live: Callable[[], BaseDetector] | None,
    ) -> None:
        self._cache = cache
        self._engine = engine
        self._live_factory = live
        self._live: BaseDetector | None = None
        self.hits = 0
        self.live_runs = 0

    @property
    def live_detector(self) -> BaseDetector | None:
        return self._live

    def detect(self, text: str) -> list[PIISpan]:
        spans = self._cache.spans(self._engine, text)
        if spans is not None:
            self.hits += 1
            return spans
        if self._live_factory is None:
            raise UncachedTextError(
                f"{self._engine}: this engine is precomputed for the demo texts only"
            )
        if self._live is None:
            self._live = self._live_factory()
        self.live_runs += 1
        return self._live.detect(text)
