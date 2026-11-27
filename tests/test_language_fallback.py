from __future__ import annotations

import warnings

import pytest

import anonymizer.language as lang
import anonymizer.pipeline as pl
from anonymizer.pipeline import AnonymizationPipeline


def test_unsupported_language_warns_with_code():
    with pytest.warns(UserWarning, match=r"'xx'.*names.*may be missed"):
        assert lang.model_for_language("xx") == "en_core_web_trf"


def test_supported_language_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lang.model_for_language("nl") == "nl_core_news_lg"


def test_detect_language_failure_warns():
    pytest.importorskip("lingua")
    with pytest.warns(UserWarning, match=r"names in other languages may be missed"):
        assert lang.detect_language("1234 5678") == "en"


def test_corpus_all_failed_warns_and_falls_back():
    pytest.importorskip("lingua")
    with pytest.warns(UserWarning, match=r"could not be detected"):
        assert lang.detect_corpus_language(["1234", "5678"]) == "en"


def test_corpus_ignores_undetectable_lines_instead_of_voting_english(monkeypatch):
    def fake_raw(text):
        return None if text.isdigit() else "nl"
    monkeypatch.setattr(lang, "_detect_raw", fake_raw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lang.detect_corpus_language(
            ["1", "2", "3", "Goed werk, duidelijke uitleg dit kwartaal."]
        ) == "nl"


MIXED_CORPUS = [
    "El profesor explicó muy bien la materia durante las clases.",
    "La universidad debería mejorar el apoyo a los estudiantes.",
    "La secretaría tardó mucho en responder a mi correo sobre la solicitud.",
    "La asignatura fue interesante, pero los exámenes fueron muy difíciles.",
    "Pido más ejercicios para practicar antes de los exámenes.",
    "Le cours n'a pas donné assez de retours sur les examens.",
    "Les explications pendant le cours étaient parfois difficiles à suivre.",
    "Bon travail, les devoirs étaient clairs et instructifs ce trimestre.",
    "The professor explained the material clearly during the lectures.",
    "I enjoyed the course, the assignments were well structured.",
]


def test_mixed_spanish_french_english_corpus_votes_deterministically():
    pytest.importorskip("lingua")
    with pytest.warns(UserWarning, match=r"mixes languages"):
        votes = [lang.detect_corpus_language(list(MIXED_CORPUS)) for _ in range(5)]
    assert len(set(votes)) == 1
    assert votes[0] == "es"


def test_detector_instance_is_shared_across_calls(monkeypatch):
    pytest.importorskip("lingua")
    monkeypatch.setattr(lang, "_detector", None)
    first = lang._get_detector()
    assert lang._get_detector() is first


def test_empty_corpus_is_silent_english():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lang.detect_corpus_language(["", "  "]) == "en"


def test_pipeline_exposes_language_warnings(monkeypatch):
    class Fake:
        def __init__(self, model_name, ner_labels=None, **_):
            self.model_name = model_name
        def detect(self, text):
            return []
    monkeypatch.setattr(pl, "SpacyNERDetector", Fake)
    monkeypatch.setattr(lang, "is_model_installed", lambda name: True)
    monkeypatch.setattr(lang, "_detect_raw", lambda t: "xx")
    p = AnonymizationPipeline(auto_language=True)
    assert p.language_warnings == []
    with pytest.warns(UserWarning):
        p.anonymize_lines(["whatever text here"])
    assert len(p.language_warnings) == 1
    assert "'xx'" in p.language_warnings[0]
    p.reset_language()
    assert p.language_warnings == []


UNSUPPORTED_CORPORA = {
    "pl": [
        "Wykładowca bardzo dobrze tłumaczył materiał, ale egzamin był zbyt trudny.",
        "Zajęcia były ciekawe, chociaż sala była za mała dla wszystkich studentów.",
        "Proszę o więcej przykładów i zadań przed kolokwium końcowym.",
    ],
    "tr": [
        "Hoca dersi çok iyi anlattı ama sınav gerçekten çok zordu.",
        "Ödevler faydalıydı fakat geri bildirim çok geç geldi.",
        "Derslerde daha fazla örnek çözülmesini istiyorum.",
    ],
    "ro": [
        "Profesorul a explicat foarte bine materia, dar examenul a fost prea greu.",
        "Cursurile au fost interesante, însă sala era prea mică pentru toți studenții.",
        "Aș dori mai multe exemple și exerciții înainte de examenul final.",
    ],
}


@pytest.mark.parametrize("code", sorted(UNSUPPORTED_CORPORA))
def test_unsupported_language_reaches_fallback_warning(code):
    pytest.importorskip("lingua")
    detected = lang.detect_corpus_language(UNSUPPORTED_CORPORA[code])
    assert detected == code
    assert detected not in lang.LANGUAGE_MODEL_MAP
    with pytest.warns(UserWarning, match=rf"No spaCy model mapping for language '{code}'"):
        assert lang.model_for_language(detected) == "en_core_web_trf"


@pytest.mark.parametrize("code", sorted(UNSUPPORTED_CORPORA))
def test_unsupported_single_line_keeps_its_own_code(code):
    pytest.importorskip("lingua")
    assert lang.detect_language(UNSUPPORTED_CORPORA[code][0]) == code


SUPPORTED_SENTENCES = {
    "en": "The professor explained the material clearly during the lectures.",
    "el": "Ο καθηγητής εξήγησε πολύ καλά το μάθημα στις διαλέξεις.",
    "de": "Die Vorlesung war gut strukturiert, aber die Prüfung war viel zu schwer.",
    "nl": "De uitleg tijdens het college was soms moeilijk te volgen.",
    "fr": "Le professeur a très bien expliqué le cours, mais l'examen était trop difficile.",
    "es": "El profesor explicó muy bien la materia, pero el examen fue demasiado difícil.",
    "it": "Il professore ha spiegato molto bene la materia, ma l'esame era troppo difficile.",
    "pt": "O professor explicou muito bem a matéria, mas o exame foi difícil demais.",
}


def test_every_supported_language_has_a_sentence():
    assert set(SUPPORTED_SENTENCES) == set(lang.LANGUAGE_MODEL_MAP)


@pytest.mark.parametrize("code", sorted(SUPPORTED_SENTENCES))
def test_supported_language_detected_on_realistic_sentence(code):
    pytest.importorskip("lingua")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lang.detect_language(SUPPORTED_SENTENCES[code]) == code
        assert lang.detect_corpus_language([SUPPORTED_SENTENCES[code]]) == code


SHORT_REPLIES = ["ok", "fine", "Jan", "Good", "Thanks!", "n/a", "10/10",
                 "no comment", "Jan Kowalski", "Ana Lindqvist"]


@pytest.mark.parametrize("text", SHORT_REPLIES)
def test_short_line_does_not_vote(text):
    assert lang._detect_raw(text) is None


def test_short_lines_cannot_outvote_the_real_language(monkeypatch):
    pytest.importorskip("lingua")
    corpus = ["ok", "fine", "Jan", "ok", "Good", "fine", "Jan", "ok",
              SUPPORTED_SENTENCES["nl"]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lang.detect_corpus_language(corpus) == "nl"


def test_short_lines_do_not_consume_the_sample(monkeypatch):
    seen = []

    def fake_raw(text):
        seen.append(text)
        return "nl"

    monkeypatch.setattr(lang, "_detect_raw", fake_raw)
    corpus = ["ok"] * 50 + ["Het tentamen was veel te moeilijk dit jaar."]
    assert lang.detect_corpus_language(corpus, sample_size=5) == "nl"
    assert seen == ["Het tentamen was veel te moeilijk dit jaar."]


def test_corpus_of_only_short_replies_warns_and_falls_back():
    with pytest.warns(UserWarning, match=r"could not be detected"):
        assert lang.detect_corpus_language(["ok", "fine", "Jan", "Thanks!"]) == "en"


def test_low_confidence_line_does_not_vote(monkeypatch):
    class Conf:
        def __init__(self, value):
            self.value = value
            self.language = None

    class Detector:
        def compute_language_confidence_values(self, text):
            return [Conf(lang.MIN_CONFIDENCE / 2)]

    monkeypatch.setattr(lang, "_detector", Detector())
    assert lang._detect_raw("long enough text with several words here") is None


def test_mixed_corpus_with_unsupported_majority_warns():
    pytest.importorskip("lingua")
    corpus = UNSUPPORTED_CORPORA["pl"] + [SUPPORTED_SENTENCES["en"]]
    with pytest.warns(UserWarning, match=r"mixes languages.*'en'"):
        assert lang.detect_corpus_language(corpus) == "pl"


def test_mixed_corpus_warns_about_minority_language():
    pytest.importorskip("lingua")
    with pytest.warns(UserWarning, match=r"model for 'es'.*'fr', 'en'"):
        assert lang.detect_corpus_language(list(MIXED_CORPUS)) == "es"


def test_small_minority_does_not_warn():
    pytest.importorskip("lingua")
    corpus = [SUPPORTED_SENTENCES["de"]] * 9 + [SUPPORTED_SENTENCES["en"]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lang.detect_corpus_language(corpus) == "de"


def test_pipeline_routes_polish_corpus_to_fallback_with_warning(monkeypatch):
    pytest.importorskip("lingua")
    loaded = []

    class Fake:
        def __init__(self, model_name, ner_labels=None, **_):
            loaded.append(model_name)

        def detect(self, text):
            return []

    monkeypatch.setattr(pl, "SpacyNERDetector", Fake)
    monkeypatch.setattr(lang, "is_model_installed", lambda name: True)
    p = AnonymizationPipeline(auto_language=True)
    with pytest.warns(UserWarning, match=r"'pl'"):
        p.anonymize_lines(list(UNSUPPORTED_CORPORA["pl"]))
    assert loaded == ["en_core_web_trf"]
    assert any("'pl'" in w for w in p.language_warnings)
