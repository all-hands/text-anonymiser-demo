from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from anonymizer.detectors import BaseDetector, PIISpan
from anonymizer.pipeline import AnonymizationPipeline
from anonymizer.replacer import (
    PseudonymAssigner,
    load_pseudonym_map,
    save_pseudonym_map,
)

ROOT = Path(__file__).resolve().parents[1]


class RuleDetector(BaseDetector):
    def __init__(self, *rules: tuple[str, str]) -> None:
        self.rules = rules

    def detect(self, text: str) -> list[PIISpan]:
        spans: list[PIISpan] = []
        for needle, label in self.rules:
            start = text.find(needle)
            if start >= 0:
                spans.append(PIISpan(start, start + len(needle), label))
        return spans


def make_pipeline(
    rules: list[tuple[str, str]], **kwargs
) -> AnonymizationPipeline:
    pipe = AnonymizationPipeline(spacy_model=None, **kwargs)
    pipe._detectors = [RuleDetector(*rules)]
    return pipe


def test_same_name_case_insensitive_gets_one_token() -> None:
    a = PseudonymAssigner()
    tokens = {
        a.assign("NAME", text)[0]
        for text in ("Jan de Vries", "JAN DE VRIES", "jan de vries")
    }
    assert tokens == {"NAME_1"}


def test_distinct_people_get_distinct_tokens() -> None:
    a = PseudonymAssigner()
    assert a.assign("NAME", "Jan de Vries")[0] == "NAME_1"
    assert a.assign("NAME", "Marie Jansen")[0] == "NAME_2"


def test_surname_links_to_full_name_already_seen() -> None:
    a = PseudonymAssigner()
    full = a.assign("NAME", "Jan de Vries")
    with_tv = a.assign("NAME", "de Vries")
    bare = a.assign("NAME", "Vries")
    assert full[0] == with_tv[0] == bare[0] == "NAME_1"
    assert full[1] == "Jan de Vries"
    document = a.to_document()
    (record,) = document["records"]
    assert record["canonical"] == "Jan de Vries"
    assert set(record["aliases"]) == {"de Vries", "Vries"}


def test_surname_only_seen_first_is_adopted_by_full_name() -> None:
    a = PseudonymAssigner()
    surname_first = a.assign("NAME", "de Vries")
    full = a.assign("NAME", "Jan de Vries")
    assert surname_first[0] == full[0] == "NAME_1"
    assert full[1] == "Jan de Vries"
    (record,) = a.to_document()["records"]
    assert record["canonical"] == "Jan de Vries"
    assert "de Vries" in record["aliases"]


def test_tussenvoegsels_are_ignored_when_comparing() -> None:
    a = PseudonymAssigner()
    assert a.assign("NAME", "Jan van der Berg")[0] == "NAME_1"
    assert a.assign("NAME", "van der Berg")[0] == "NAME_1"
    assert a.assign("NAME", "Jan de Vries")[0] == "NAME_2"
    assert a.assign("NAME", "Jan Vries")[0] == "NAME_2"


def test_ambiguous_surname_is_never_merged() -> None:
    a = PseudonymAssigner()
    jan = a.assign("NAME", "Jan de Vries")[0]
    piet = a.assign("NAME", "Piet de Vries")[0]
    later = a.assign("NAME", "de Vries")[0]
    assert jan == "NAME_1"
    assert piet == "NAME_2"
    assert later == "NAME_3"
    assert a.assign("NAME", "de Vries")[0] == "NAME_3"


def test_bare_given_name_is_consistent_but_not_linked() -> None:
    a = PseudonymAssigner()
    assert a.assign("NAME", "Jan")[0] == "NAME_1"
    assert a.assign("NAME", "Jan")[0] == "NAME_1"
    assert a.assign("NAME", "Janneke")[0] == "NAME_2"


def test_non_name_labels_dedupe_case_insensitively() -> None:
    a = PseudonymAssigner()
    assert a.assign("EMAIL", "Jan.DeVries@Example.ORG")[0] == "EMAIL_1"
    assert a.assign("EMAIL", "jan.devries@example.org")[0] == "EMAIL_1"
    assert a.assign("EMAIL", "other@example.org")[0] == "EMAIL_2"


def test_pronouns_are_not_numbered() -> None:
    a = PseudonymAssigner()
    assert a.assign("PRONOUN", "she") is None
    text = "she said"
    spans = [PIISpan(0, 3, "PRONOUN")]
    redacted, assignments = a.substitute(text, spans)
    assert redacted == "[PRONOUN] said"
    assert assignments == {}


def test_reset_clears_all_state() -> None:
    a = PseudonymAssigner()
    a.assign("NAME", "Jan de Vries")
    a.reset()
    assert a.flat_map == {}
    assert a.to_document()["records"] == []
    assert a.assign("NAME", "Marie Jansen")[0] == "NAME_1"


NAME_RULES = [
    ("Jan de Vries", "NAME"),
    ("de Vries", "NAME"),
    ("Marie Jansen", "NAME"),
]

CORPUS = [
    "Jan de Vries explained it clearly.",
    "Ask de Vries if you disagree.",
    "Marie Jansen agreed with Jan de Vries.",
]


def test_cross_comment_consistency_through_pipeline() -> None:
    pipe = make_pipeline(NAME_RULES, consistent=True)
    out = pipe.anonymize_lines(CORPUS)
    assert out[0] == "[NAME_1] explained it clearly."
    assert out[1] == "Ask [NAME_1] if you disagree."
    assert out[2] == "[NAME_2] agreed with [NAME_1]."
    assert pipe.pseudonym_map == {
        "NAME_1": "Jan de Vries",
        "NAME_2": "Marie Jansen",
    }


def test_default_mode_is_unchanged_without_consistent() -> None:
    pipe = make_pipeline(NAME_RULES)
    out = pipe.anonymize_lines(CORPUS)
    assert out[0] == "[NAME] explained it clearly."
    assert out[1] == "Ask [NAME] if you disagree."
    assert out[2] == "[NAME] agreed with [NAME]."
    assert pipe.pseudonym_map == {}


def test_numbering_resets_between_corpus_runs() -> None:
    rules = NAME_RULES + [("Anna Bakker", "NAME")]
    pipe = make_pipeline(rules, consistent=True)
    _, first = pipe.anonymize_text("\n".join(CORPUS))
    assert set(first.pseudonym_map) == {"NAME_1", "NAME_2"}
    _, second = pipe.anonymize_text("Anna Bakker was helpful.")
    assert second.pseudonym_map == {"NAME_1": "Anna Bakker"}


def test_stats_carry_pseudonym_map_and_document() -> None:
    pipe = make_pipeline(NAME_RULES, consistent=True)
    _, stats = pipe.anonymize_text("\n".join(CORPUS))
    assert stats.pseudonym_map["NAME_1"] == "Jan de Vries"
    document = pipe.pseudonym_map_document()
    assert document is not None
    assert document["format"] == "text-anonymiser-pseudonym-map"
    assert document["records"][0]["canonical"] == "Jan de Vries"
    assert "de Vries" in document["records"][0]["aliases"]


def test_structured_output_resets_and_maps() -> None:
    pipe = make_pipeline(NAME_RULES, consistent=True)
    pipe.anonymize_text("\n".join(CORPUS))
    records, stats = pipe.anonymize_structured(CORPUS[0])
    assert stats.pseudonym_map == {"NAME_1": "Jan de Vries"}
    assert records[0].anonymized == "[NAME_1] explained it clearly."


@pytest.fixture
def map_document() -> dict:
    a = PseudonymAssigner()
    a.assign("NAME", "Jan de Vries")
    a.assign("NAME", "de Vries")
    return a.to_document()


def test_plaintext_map_roundtrip_and_0600(tmp_path, map_document) -> None:
    path = tmp_path / "map.json"
    save_pseudonym_map(path, map_document)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = load_pseudonym_map(path)
    assert loaded == map_document
    assert loaded["format"] == "text-anonymiser-pseudonym-map"


def test_plaintext_map_tightens_preexisting_wide_file(
    tmp_path, map_document
) -> None:
    path = tmp_path / "map.json"
    path.write_text("old", encoding="utf-8")
    os.chmod(path, 0o644)
    save_pseudonym_map(path, map_document)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_encrypted_map_roundtrip_hides_originals(
    tmp_path, map_document
) -> None:
    path = tmp_path / "map.json"
    save_pseudonym_map(path, map_document, password="hunter2")
    raw = path.read_bytes()
    assert b"Jan de Vries" not in raw
    assert load_pseudonym_map(path, password="hunter2") == map_document


def test_encrypted_map_detects_tampering(tmp_path, map_document) -> None:
    path = tmp_path / "map.json"
    save_pseudonym_map(path, map_document, password="hunter2")

    envelope = json.loads(path.read_text(encoding="utf-8"))
    b64 = envelope["data"]
    flipped = ("A" if b64[10] != "A" else "B") + b64[1:]
    assert flipped != b64
    envelope["data"] = flipped
    path.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(ValueError):
        load_pseudonym_map(path, password="hunter2")


def test_encrypted_map_rejects_wrong_password(tmp_path, map_document) -> None:
    path = tmp_path / "map.json"
    save_pseudonym_map(path, map_document, password="hunter2")
    with pytest.raises(ValueError, match="authentication failed"):
        load_pseudonym_map(path, password="wrong")


def test_password_mismatches_are_refused(tmp_path, map_document) -> None:
    plain = tmp_path / "plain.json"
    save_pseudonym_map(plain, map_document)
    with pytest.raises(ValueError, match="plaintext"):
        load_pseudonym_map(plain, password="x")

    enc = tmp_path / "enc.json"
    save_pseudonym_map(enc, map_document, password="hunter2")
    with pytest.raises(ValueError, match="password-encrypted"):
        load_pseudonym_map(enc)


CLI_TEXT = (
    "Mail jan.devries@example.org or JAN.DEVRIES@EXAMPLE.ORG today.\n"
    "Also mail marie@example.com.\n"
)


def run_cli(tmp_path, *flags, password_stdin: str | None = None):
    src, dst = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text(CLI_TEXT, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anonymize.py"),
         "-i", str(src), "-o", str(dst), "--no-ner", *flags],
        capture_output=True, text=True, cwd=ROOT,
        input=password_stdin, check=False,
    )
    return proc, dst


def test_cli_default_output_has_no_numbered_tokens(tmp_path) -> None:
    proc, dst = run_cli(tmp_path)
    assert proc.returncode == 0, proc.stderr
    out = dst.read_text(encoding="utf-8")
    assert "[EMAIL]" in out
    assert "[EMAIL_1]" not in out


def test_cli_consistent_numbers_same_email_across_comments(tmp_path) -> None:
    proc, dst = run_cli(tmp_path, "--consistent")
    assert proc.returncode == 0, proc.stderr
    out = dst.read_text(encoding="utf-8")
    assert out.count("[EMAIL_1]") == 2
    assert "[EMAIL_2]" in out


def test_cli_save_map_plaintext_implies_consistent(tmp_path) -> None:
    map_path = tmp_path / "key.json"
    proc, dst = run_cli(tmp_path, "--save-map", str(map_path))
    assert proc.returncode == 0, proc.stderr
    assert "[EMAIL_1]" in dst.read_text(encoding="utf-8")

    assert stat.S_IMODE(map_path.stat().st_mode) == 0o600
    document = load_pseudonym_map(map_path)
    canonicals = {r["canonical"] for r in document["records"]}
    assert canonicals == {"jan.devries@example.org", "marie@example.com"}
    assert "PLAINTEXT" in proc.stdout


def test_cli_save_map_encrypted_roundtrip(tmp_path) -> None:
    map_path = tmp_path / "key.json"
    proc, _dst = run_cli(tmp_path, "--save-map", str(map_path),
                         "--map-password", "s3cret")
    assert proc.returncode == 0, proc.stderr
    assert b"jan.devries@example.org" not in map_path.read_bytes()
    document = load_pseudonym_map(map_path, password="s3cret")
    canonicals = {r["canonical"] for r in document["records"]}
    assert "jan.devries@example.org" in canonicals
    assert "marie@example.com" in canonicals


def test_cli_map_password_requires_save_map(tmp_path) -> None:
    proc, _ = run_cli(tmp_path, "--map-password", "s3cret")
    assert proc.returncode != 0
    assert "--map-password requires --save-map" in proc.stderr
