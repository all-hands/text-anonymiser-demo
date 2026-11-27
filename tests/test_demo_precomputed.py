from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from anonymizer.aggregator import ThemesModel
from anonymizer.llm import demo_backend as db
from anonymizer.llm.demo_backend import DemoBackend
from anonymizer.paraphraser import _SYSTEM_PROMPT as PARA_PROMPT

DEMO = Path(__file__).resolve().parents[1] / "demo"
LINES = [ln for ln in (DEMO / "sample_comments.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
PARAS = json.loads((DEMO / "paraphrases.json").read_text(encoding="utf-8"))
AGG = json.loads((DEMO / "aggregate.json").read_text(encoding="utf-8"))

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?:\+\d[\d -]{7,}|\b0\d{4} ?\d{6}\b|\b\d{3}-\d{3}-\d{4}\b)")
ID = re.compile(r"\b[SE]-\d{3,}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,}")
HANDLE = re.compile(r"@\w{3,}")


@pytest.fixture(autouse=True)
def _bundled(monkeypatch):
    monkeypatch.delenv("TEXT_ANONYMISER_DEMO_SAMPLE", raising=False)
    db._load_corpus.cache_clear()
    yield
    db._load_corpus.cache_clear()


def _backend() -> DemoBackend:
    return DemoBackend(delay=0)


def _generated_names() -> set[str]:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "make_demo_comments.py"
    spec = importlib.util.spec_from_file_location("make_demo_comments", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fictional_names(mod.load_jsonl(mod.SOURCE / "comments.jsonl"))


HAND_NAMES = {
    "Maria",
    "Solano",
    "Tobias",
    "Brandt",
    "Yasmin",
    "Okafor",
    "Henrik",
    "Vosloo",
    "Lucia",
    "Ferreira",
    "Pemberton",
    "Chidi",
    "Nwankwo",
    "Sofia",
    "Benaissa",
    "Gregor",
    "Lindholm",
    "Amara",
    "Johnson",
    "Ines",
    "Carvalho",
    "Oliver",
    "Pacheco",
    "Priyanka",
    "Raghunathan",
    "Mateusz",
    "Kowalczyk",
    "Zofia",
    "Jasmine",
    "Okonkwo",
    "Hamid",
    "Richard",
    "Eze",
    "Hollingsworth",
    "Tomas",
    "Agnieszka",
    "Lena",
    "Nadine",
    "Matthias",
    "Amina",
    "Diallo",
    "Elodie",
    "Valentina",
    "Rodrigo",
    "Escalante",
    "Nikhil",
    "Sundaram",
    "Gwen",
    "Abernathy",
    "Ruth",
    "Abimbola",
    "Kenji",
    "Watanabe",
    "Kwabena",
    "Mensah",
    "Sunita",
    "Hannah",
    "Peter",
    "Oduya",
    "Malik",
    "Hassan",
    "Ravi",
    "Chandrasekaran",
    "Sanne",
    "Joost",
    "Daan",
    "Hoekstra",
    "Marieke",
    "Janssen",
    "Claire",
    "Montgomery",
    "Oscar",
    "Lindgren",
    "Fatima",
    "Rashid",
    "Thomas",
    "Leblanc",
    "Owen",
    "Mbeki",
    "Ayesha",
    "Mukherjee",
    "Dominic",
    "Osei",
    "Javier",
    "Antonio",
    "Perez",
}


def _names() -> set[str]:
    text = "\n".join(LINES[:30])
    names: set[str] = set()
    cap = r"[A-ZÀ-Ý][\w'’-]+"
    titled = rf"(?:Dr\.|Mr\.|Ms\.|Prof\.|Professor|Madame|Frau|profesor)\s+((?:{cap})(?:\s+{cap})?)"
    intro = rf"(?:I am|My name is|Mein Name ist|Je suis|Soy|Ich bin)\s+((?:{cap})(?:\s+{cap})?)"
    for m in re.finditer(titled, text):
        names.update(m.group(1).split())
    for m in re.finditer(intro, text):
        names.update(m.group(1).split())
    for m in re.finditer(rf"({cap})\s+\S+@", text):
        names.add(m.group(1))
    names.update(HAND_NAMES)
    names.update(_generated_names())
    names -= {"I", "Ich", "Ik", "Je", "Soy", "Mein", "Name", "Overall", "Lecturer"}
    return {n for n in names if len(n) > 2}


def _redactions(line: str) -> dict[str, str]:
    base = EMAIL.sub("[EMAIL]", line)
    base = re.sub(r"\+?\d[\d -]{8,}\d", "[PHONE]", base)
    base = ID.sub("[ID]", base)
    names = sorted(_names(), key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    return {
        "placeholders": pattern.sub("[NAME]", base),
        "pseudonyms": pattern.sub("[NAME_1]", base).replace("[EMAIL]", "[EMAIL_1]"),
        "regex_only": base,
        "raw": line,
    }


def test_paraphrase_matches_every_sample_under_every_style() -> None:
    be = _backend()
    for i, line in enumerate(LINES):
        for style, text in _redactions(line).items():
            assert be.complete(PARA_PROMPT, text) == PARAS[i], (i, style)


def test_unknown_text_falls_back_to_rules() -> None:
    text = "Honestly, the exam was really too hard. The slides were good."
    out = _backend().complete(PARA_PROMPT, text)
    assert out == db.paraphrase_text(text)
    assert out not in PARAS


def test_overridden_sample_without_siblings_falls_back(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "s.txt"
    sample.write_text(LINES[0] + "\n", encoding="utf-8")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_SAMPLE", str(sample))
    assert _backend().complete(PARA_PROMPT, LINES[0]) == db.paraphrase_text(LINES[0])


def test_overridden_sample_with_sibling_json_is_used(tmp_path, monkeypatch) -> None:
    sample = tmp_path / "s.txt"
    sample.write_text(LINES[0] + "\n", encoding="utf-8")
    (tmp_path / "paraphrases.json").write_text(json.dumps(["custom"]), encoding="utf-8")
    (tmp_path / "aggregate.json").write_text(json.dumps({"themes": []}), encoding="utf-8")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_SAMPLE", str(sample))
    assert _backend().complete(PARA_PROMPT, LINES[0]) == "custom"


def _request(comments: list[str]) -> str:
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(comments, 1))
    return f"Total comments: {len(comments)}\n\nComments:\n{numbered}"


def _structured(comments: list[str]) -> dict:
    raw = _backend().complete_structured("sys", _request(comments), {})
    ThemesModel.model_validate_json(raw)
    return json.loads(raw)


def test_full_corpus_returns_precomputed_themes() -> None:
    out = _structured([_redactions(line)["placeholders"] for line in LINES])
    assert out["themes"] == AGG["themes"]
    assert len(out["themes"]) == 13


def test_subset_of_the_corpus_does_not_reuse_whole_corpus_themes() -> None:
    picked = [20, 3, 11, 0, 27, 5, 14, 8, 25, 1]
    out = _structured([_redactions(LINES[i])["regex_only"] for i in picked])
    assert out["themes"] != AGG["themes"]
    assert "demo simulator" in json.dumps(out)
    covered = sorted(i for t in out["themes"] for i in t["source_indices"])
    assert covered == list(range(1, len(picked) + 1))
    for theme in out["themes"]:
        assert theme["comment_count"] == len(theme["source_indices"])


def test_unmatched_comment_is_not_dropped_from_the_themes() -> None:
    comments = [_redactions(line)["placeholders"] for line in LINES] + ["Unrelated new concern."]
    out = _structured(comments)
    covered = {i for t in out["themes"] for i in t["source_indices"]}
    assert len(comments) in covered
    assert out["themes"] != AGG["themes"]


def test_edited_line_does_not_get_the_stored_rewrite() -> None:
    edited = LINES[0] + " A ceiling tile fell this morning."
    out = _backend().complete(PARA_PROMPT, edited)
    assert out != PARAS[0]
    assert "ceiling tile" in out


def test_simulator_summary_states_no_count_and_no_authors() -> None:
    for comments in (["Parking is terrible."], ["Parking is terrible."] * 5):
        out = _structured(comments)
        for theme in out["themes"]:
            assert not re.search(r"\d", theme["summary"]), theme["summary"]
            assert "author" not in theme["summary"].lower()


def test_mostly_unknown_corpus_uses_keyword_fallback() -> None:
    comments = [LINES[0]] + ["The exam was too hard and the grading unclear."] * 4
    out = _structured(comments)
    assert "demo simulator" in json.dumps(out)
    assert out["themes"] != AGG["themes"]


def test_precomputed_files_validate() -> None:
    ThemesModel.model_validate(AGG)
    assert len(PARAS) == len(LINES) >= 150
    assert all(1 <= i <= len(LINES) for t in AGG["themes"] for i in t["source_indices"])


def test_no_pii_in_precomputed_outputs() -> None:
    blobs = list(PARAS) + [json.dumps(AGG, ensure_ascii=False)]
    names = _names()
    assert len(names) > 40
    for blob in blobs:
        for rx in (EMAIL, PHONE, ID, IBAN, HANDLE):
            assert not rx.search(blob), (rx.pattern, blob[:80])
        for n in names:
            assert not re.search(rf"\b{re.escape(n)}\b", blob), (n, blob[:80])


def test_sample_path_falls_back_to_cwd_demo_dir(monkeypatch, tmp_path) -> None:
    from anonymizer.llm import demo_backend

    monkeypatch.delenv(demo_backend.SAMPLE_ENV_VAR, raising=False)
    monkeypatch.setattr(demo_backend, "_BUNDLED_DIR", tmp_path / "missing")
    (tmp_path / "demo").mkdir()
    sample = tmp_path / "demo" / "sample_comments.txt"
    sample.write_text("x\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert demo_backend._sample_path() == sample


def test_aggregate_stats_map_redacted_lines_back_to_input_lines() -> None:
    from anonymizer import AnonymizationPipeline, ProtectionLevel

    raw = LINES[:3]
    text = "\n".join([raw[0], "", "[IMAGE]", raw[1], "   ", raw[2]])
    pipe = AnonymizationPipeline(
        spacy_model=None, level=ProtectionLevel.AGGREGATE, llm=_backend(),
    )
    _, stats = pipe.anonymize_text(text)
    input_lines = text.splitlines()
    assert stats.redacted_line_indices == [0, 3, 5]
    assert len(stats.redacted_lines) == len(stats.redacted_line_indices)
    for idx in stats.redacted_line_indices:
        assert input_lines[idx] in raw


def test_flag_skips_blank_lines_but_keeps_line_alignment() -> None:
    from anonymizer import AnonymizationPipeline, ProtectionLevel

    calls: list[str] = []
    backend = _backend()
    original = backend.complete_batch

    def spy(system, prompts, **kw):
        calls.extend(prompts)
        return original(system, prompts, **kw)

    backend.complete_batch = spy  # type: ignore[method-assign]
    text = "\n".join([LINES[0], "", LINES[1], "   "])
    pipe = AnonymizationPipeline(spacy_model=None, level=ProtectionLevel.FLAG, llm=backend)
    _, stats = pipe.anonymize_text(text)
    assert len(stats.risk_assessments) == 4
    assert len(calls) == 2
    assert stats.risk_assessments[1].score == 0.0
    assert stats.risk_assessments[3].score == 0.0
    assert stats.risk_assessments[0].score > 0.0
