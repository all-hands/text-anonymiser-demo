from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _generator():
    spec = importlib.util.spec_from_file_location(
        "make_demo_sets", ROOT / "scripts" / "make_demo_sets.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


GEN = _generator()
INDEX = json.loads((ROOT / "demo" / "sets" / "index.json").read_text(encoding="utf-8"))["sets"]
SET_TEXT = {s["file"]: (ROOT / "demo" / s["file"]).read_text(encoding="utf-8") for s in INDEX}
NEW = "\n".join(t for f, t in SET_TEXT.items() if f.startswith("sets/"))


def test_generator_reproduces_the_committed_sets_byte_for_byte() -> None:
    files = GEN.build()
    assert files == GEN.build()
    for name, body in files.items():
        assert (ROOT / "demo" / "sets" / name).read_text(encoding="utf-8") == body, name


def test_index_matches_the_files() -> None:
    assert INDEX[0]["file"] == "sample_comments.txt"
    assert len(INDEX) >= 6
    for s in INDEX:
        lines = SET_TEXT[s["file"]].splitlines()
        assert len(lines) == s["count"], s["file"]
        assert all(ln.strip() and ln == ln.strip() for ln in lines), s["file"]
        assert s["title"] and s["description"]


def test_sets_are_large_and_varied() -> None:
    lines = NEW.splitlines()
    assert len(lines) >= 150
    assert sum(s["count"] for s in INDEX) >= 300
    words = [len(ln.split()) for ln in lines]
    assert min(words) <= 3 and max(words) >= 150
    langs = {lang for s in INDEX[1:] for lang in s["languages"]}
    assert langs >= {"en", "de", "nl", "fr", "es", "it", "pt", "el"}
    for needle in ("@", "QQ ", "DEMO", "TKT-2026-", "S-", "Subject:", "Present:",
                   "To whom it may concern"):
        assert needle in NEW, needle


_RESERVED = ("example.org", "example.com", "example.net", "example.edu", "invalid")


def _reserved_domain(domain: str) -> bool:
    d = domain.lower().rstrip(".")
    return any(d == base or d.endswith("." + base) for base in _RESERVED)


def test_reserved_domain_rejects_near_misses() -> None:
    assert _reserved_domain("example.org") and _reserved_domain("mail.example.org")
    assert _reserved_domain("staff.invalid")
    assert not _reserved_domain("otherexample.org")
    assert not _reserved_domain("example.org.evil.com")
    assert not _reserved_domain("invalid.com")


def test_values_are_visibly_fictional() -> None:
    domains = set(re.findall(r"@([\w.-]+\.[a-z]+)\b", NEW))
    assert domains
    for d in domains:
        assert _reserved_domain(d), d
    for iban in re.findall(r"\b[A-Z]{2}\d{2}(?: [A-Z0-9]{1,4}){3,}", NEW):
        assert iban.replace(" ", "")[4:8] == "DEMO", iban
    for ni in re.findall(r"\b[A-Z]{2} \d{2} \d{2} \d{2} [A-D]\b", NEW):
        assert ni.startswith("QQ"), ni
    phones = re.findall(r"(?:\+\d{1,3} )?\(?\d{3,5}\)?[ .-]\d{3}[ .-]?\d{3,4}\b", NEW)
    assert len(phones) >= 50
    for p in phones:
        digits = re.sub(r"\D", "", p)
        assert ("7700900" in digits or "2079460" in digits or "5550" in digits[-7:]
                or "DEMO" in p), p

