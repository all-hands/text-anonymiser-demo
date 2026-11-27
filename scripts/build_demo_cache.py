#!/usr/bin/env python3
"""Precompute the demo's NER detections with the real pipeline (on a machine with the models).

Runs ``build_pipeline`` + ``run_text`` at the redact level, exactly as the app
does, over every demo set (``demo/sets/index.json``) for each engine and
detection mode, records every span the NER detector returns for every line,
and writes ``demo/precomputed/ner_spans.json`` (see anonymizer/demo_cache.py).
An engine whose model is not installed or not in the local Hugging Face cache
fails loudly; nothing is approximated. Existing engines in the file are kept
unless rebuilt, so engines that need different environments can be added in
separate runs.

Needs the full dependency set (requirements-dev.lock.txt) (spaCy, GLiNER, Presidio, torch); a GPU is used when
torch sees one. Hugging Face access is forced offline (cached weights only).

Usage::

    HF_HOME=... python scripts/build_demo_cache.py                  # default engines
    HF_HOME=... python scripts/build_demo_cache.py --engine gliner:nvidia/gliner-PII
    python scripts/build_demo_cache.py --list                       # what is cached
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from anonymizer import demo_cache as dc
from anonymizer._version import __version__
from anonymizer.detectors import BaseDetector, PIISpan
from anonymizer.ingest import read_document
from anonymizer.run_config import RunConfig, build_detector_factory, build_pipeline

DEFAULT_ENGINES = (
    "en_core_web_trf",
    "en_core_web_lg",
    "presidio:en_core_web_lg",
    "gliner:nvidia/gliner-PII",
    "gliner:knowledgator/gliner-pii-base-v1.0",
)
MODES = (("strict", True, False), ("academic", True, True), ("basic", False, False))


class Recorder(BaseDetector):
    def __init__(self, inner: BaseDetector) -> None:
        self.inner = inner
        self.seen: dict[str, list[PIISpan]] = {}

    def detect(self, text: str) -> list[PIISpan]:
        spans = self.inner.detect(text)
        self.seen[dc.text_key(text)] = spans
        return spans


def _model_info(spec: str, detector: BaseDetector) -> dict:
    from anonymizer.run_config import parse_model_spec

    s = parse_model_spec(spec)
    info: dict = {"spec": spec}
    if s.kind == "spacy":
        nlp = detector._nlp
        info["model_version"] = nlp.meta.get("version")
        import spacy
        info["spacy_version"] = spacy.__version__
        info["device"] = "gpu" if _spacy_on_gpu() else "cpu"
    elif s.kind == "gliner":
        import gliner
        import torch

        info["gliner_version"] = getattr(gliner, "__version__", "unknown")
        info["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        info["threshold"] = detector._threshold
        info["hf_revision"] = _loaded_revision(s.name)
    else:
        import presidio_analyzer
        import spacy
        info["presidio_version"] = getattr(presidio_analyzer, "__version__", None) or _dist_version(
            "presidio-analyzer")
        info["spacy_model"] = s.name
        info["spacy_model_version"] = spacy.load(s.name).meta.get("version") if s.name else None
    return info


def _loaded_revision(repo_id: str) -> str | None:
    from huggingface_hub import scan_cache_dir

    for repo in scan_cache_dir().repos:
        if repo.repo_id != repo_id:
            continue
        for rev in repo.revisions:
            if "main" in rev.refs:
                return rev.commit_hash
        revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
        if len(revs) == 1:
            return revs[0].commit_hash
        raise SystemExit(
            f"{repo_id}: several cached revisions and no 'main' ref; "
            "cannot tell which one was loaded"
        )
    return None


def _spacy_on_gpu() -> bool:
    try:
        from thinc.api import get_current_ops
        return type(get_current_ops()).__name__ == "CupyOps"
    except ImportError:
        return False


def _dist_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def build_engine(spec: str, sets: list[dict], lines: list[str]) -> dict[str, dict]:
    from anonymizer.run_config import parse_model_spec

    kind = parse_model_spec(spec).kind
    modes = MODES if kind == "spacy" else MODES[:1]
    loaded: dict[tuple, BaseDetector] = {}
    recorders: dict[str, Recorder] = {}

    def factory(model_spec: str, labels) -> BaseDetector:
        key = dc.engine_key(model_spec, labels)
        if key not in recorders:
            ident = (model_spec, tuple(sorted(labels)) if kind == "spacy" else ())
            if ident not in loaded:
                loaded[ident] = build_detector_factory(model_spec, labels)
            recorders[key] = Recorder(loaded[ident])
        return recorders[key]

    out: dict[str, dict] = {}
    for _name, strict, academic in modes:
        cfg = RunConfig(model=spec, strict=strict, academic=academic)
        t0 = time.perf_counter()
        pipeline = build_pipeline(cfg, detector_factory=factory)
        for s in sets:
            raw = read_document(Path(s["path"]).read_bytes(), Path(s["path"]).name)
            pipeline.run_text(raw)
        key = dc.engine_key(spec, dc.ner_labels_for(strict, academic))
        rec = recorders[key]
        missing = [ln for ln in lines if dc.text_key(ln) not in rec.seen]
        if missing:
            raise SystemExit(f"{key}: {len(missing)} corpus lines were never detected")
        info = _model_info(spec, rec.inner)
        info["seconds"] = round(time.perf_counter() - t0, 1)
        info["texts"] = len(rec.seen)
        out[key] = {
            "info": info,
            "spans": {k: [[sp.start, sp.end, sp.label] for sp in sorted(v)]
                      for k, v in sorted(rec.seen.items())},
        }
        print(f"{key}: {len(rec.seen)} texts, "
              f"{sum(len(v) for v in rec.seen.values())} spans, {info['seconds']} s")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", action="append", help="model spec to (re)build; repeatable")
    ap.add_argument("--list", action="store_true", help="print the cached engines and exit")
    args = ap.parse_args(argv)
    path = ROOT / dc.CACHE_RELPATH
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if args.list:
        for key, entry in old.get("engines", {}).items():
            print(key, json.dumps(entry["info"]))
        return 0

    sets = dc.demo_sets()
    lines = dc.corpus_lines(sets)
    corpus = dc.corpus_sha256(sets)
    code = dc.detector_code_sha256(ROOT)
    engines: dict[str, dict] = {}
    if old.get("meta", {}).get("corpus_sha256") == corpus and \
            old["meta"].get("detector_code_sha256") == code:
        engines = dict(old.get("engines", {}))
    elif old:
        print("corpus or detector code changed: rebuilding every engine")
    for spec in args.engine or DEFAULT_ENGINES:
        engines.update(build_engine(spec, sets, lines))

    doc = {
        "format": dc.FORMAT,
        "meta": {
            "generator": "scripts/build_demo_cache.py",
            "version": __version__,
            "built_on": dt.date.today().isoformat(),
            "corpus_sha256": corpus,
            "detector_code_sha256": code,
            "sets": [s["file"] for s in sets],
            "texts": len(set(map(dc.text_key, lines))),
        },
        "engines": dict(sorted(engines.items())),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}: {len(engines)} engines, {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
