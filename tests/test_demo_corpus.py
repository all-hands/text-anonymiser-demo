from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _generator():
    spec = importlib.util.spec_from_file_location("make_demo_comments", ROOT / "scripts" / "make_demo_comments.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


GEN = _generator()
ROWS = GEN.load_jsonl(GEN.SOURCE / "comments.jsonl")
THEMES = GEN.load_themes()
TEXT = (ROOT / "demo" / "sample_comments.txt").read_text(encoding="utf-8")


def test_generator_reproduces_the_committed_corpus_byte_for_byte() -> None:
    for name, body in GEN.build(ROWS, THEMES).items():
        assert (ROOT / "demo" / name).read_text(encoding="utf-8") == body, name


def test_sources_pass_every_rule() -> None:
    assert GEN.check_all(ROWS, THEMES) == []


def test_corpus_is_rich() -> None:
    lines = TEXT.splitlines()
    assert len(lines) >= 150
    assert {r["lang"] for r in ROWS} >= {"en", "de", "nl", "fr", "es", "it", "pt"}
    used = {t for r in ROWS for t, _ in r["themes"]}
    assert used == {t["name"] for t in THEMES}
    slots = {m.group(1).split(".")[-1] for r in ROWS for m in GEN._SLOT.finditer(r["text"])}
    assert slots >= {"email", "first", "last", "SID", "EID", "PHONE", "IBAN", "ADDRESS"}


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


def test_filled_values_are_visibly_fictional() -> None:
    domains = {d.lower() for d in re.findall(r"@([\w.-]+\.[a-z]+)", TEXT)}
    assert domains and all(_reserved_domain(d) for d in domains), domains
    for iban in re.findall(r"\b[A-Z]{2}\d{2}(?: [A-Z0-9]{1,4}){3,}", TEXT):
        assert iban.replace(" ", "")[4:8] in {"DEMO", "TEST"}, iban
    filled = GEN.Filler()
    for r in ROWS:
        filled.fill(r)
    phones = [n for n in filled.used_numbers if not n.startswith(("S-", "E-")) and "DEMO" not in n]
    assert phones
    for p in phones:
        assert "7700 900" in p or "-555-01" in p, p


def test_every_person_is_new() -> None:
    filled = GEN.Filler()
    for r in ROWS:
        filled.fill(r)
    assert len(filled.people) == len(set(filled.people))
