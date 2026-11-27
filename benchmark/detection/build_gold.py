#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path

DATA: list[tuple[str, str, str, list[tuple[str, str]]]] = [
    ("en-001", "en",
     "Professor Sarah Johnson gave excellent feedback on my dissertation draft.",
     [("Sarah Johnson", "NAME")]),
    ("en-002", "en",
     "The supervision by Dr. Michael Chen was thorough and supportive.",
     [("Michael Chen", "NAME")]),
    ("en-003", "en",
     "Miller was very responsive to emails throughout the semester.",
     [("Miller", "NAME")]),
    ("en-004", "en",
     "I met with J. van den Berg to discuss the methodology chapter.",
     [("J. van den Berg", "NAME")]),
    ("en-005", "en",
     "Dr. J. van den Berg reviewed my statistical analysis in detail.",
     [("J. van den Berg", "NAME")]),
    ("en-028", "en",
     "John's comments on my introduction were extremely helpful.",
     [("John", "NAME")]),
    ("en-029", "en",
     "I appreciated Van der Meer's patience during the revisions.",
     [("Van der Meer", "NAME")]),
    ("en-030", "en",
     "The feedback from ANNA KOWALSKI was direct but constructive.",
     [("ANNA KOWALSKI", "NAME")]),
    ("en-031", "en",
     "My co-supervisor Marie-Claire Dubois offered a second perspective.",
     [("Marie-Claire Dubois", "NAME")]),
    ("en-032", "en",
     "Both Ahmed and Priya joined the writing circle this term.",
     [("Ahmed", "NAME"), ("Priya", "NAME")]),
    ("en-035", "en",
     "Prof. Elena Rossi supervised the qualitative coding stage.",
     [("Elena Rossi", "NAME")]),
    ("en-039", "en",
     "The dissertation was marked by O'Brien and returned within a week.",
     [("O'Brien", "NAME")]),
    ("en-040", "en",
     "Sarah, my second marker, suggested tightening the abstract.",
     [("Sarah", "NAME")]),
    ("en-043", "en",
     "My mentor K.L. Tanaka pushed me to refine the argument.",
     [("K.L. Tanaka", "NAME")]),
    ("en-044", "en",
     "The panel included Dr. Ahmed Hassan and Ms. Laura Bianchi.",
     [("Ahmed Hassan", "NAME"), ("Laura Bianchi", "NAME")]),

    ("en-006", "en",
     "You can reach me at s.johnson@example.org for further questions.",
     [("s.johnson@example.org", "EMAIL")]),
    ("en-007", "en",
     "Please email the coordinator at projects.office@example.org before Friday.",
     [("projects.office@example.org", "EMAIL")]),
    ("en-033", "en",
     "Contact a.b.smith@example.org regarding the dataset licence.",
     [("a.b.smith@example.org", "EMAIL")]),
    ("en-038", "en",
     "Reach out to me via t.nguyen@example.org after graduation.",
     [("t.nguyen@example.org", "EMAIL")]),

    ("en-008", "en",
     "My student number is 384726 and it was printed on the cover sheet.",
     [("384726", "ID")]),
    ("en-009", "en",
     "The registration listed my ID as 202312345678 by mistake.",
     [("202312345678", "ID")]),
    ("en-034", "en",
     "The IRB approval code 7788990 was issued after review.",
     [("7788990", "ID")]),
    ("en-045", "en",
     "Student ID 100200300 was flagged in the plagiarism system.",
     [("100200300", "ID")]),

    ("en-010", "en",
     "Call the secretariat on +44 20 7946 0123 if you need an extension.",
     [("+44 20 7946 0123", "PHONE")]),
    ("en-011", "en",
     "The UK helpdesk number is 020 7946 0456 for enquiries.",
     [("020 7946 0456", "PHONE")]),
    ("en-012", "en",
     "I called +44 20 7946 0958 to reach the London office.",
     [("+44 20 7946 0958", "PHONE"), ("London", "LOCATION")]),

    ("en-013", "en",
     "My research was conducted at Calder Institute of Arts last year.",
     [("Calder Institute of Arts", "ORG")]),
    ("en-014", "en",
     "I completed an internship at Larkspur Consulting during the writing phase.",
     [("Larkspur Consulting", "ORG")]),
    ("en-036", "en",
     "I interviewed staff at Google and Toyota for the case study.",
     [("Google", "ORG"), ("Toyota", "ORG")]),

    ("en-015", "en",
     "The data was collected in Lisbon and Thornwick over two months.",
     [("Lisbon", "LOCATION"), ("Thornwick", "LOCATION")]),
    ("en-016", "en",
     "Fieldwork took place in Kenya and Germany during the summer.",
     [("Kenya", "LOCATION"), ("Germany", "LOCATION")]),
    ("en-041", "en",
     "During my exchange in Barcelona I gathered survey responses.",
     [("Barcelona", "LOCATION")]),

    ("en-017", "en",
     "The final defense is scheduled for June 12, 2024 at noon.",
     [("June 12, 2024", "DATE")]),
    ("en-018", "en",
     "I submitted the first draft on 15 March 2023 as agreed.",
     [("15 March 2023", "DATE")]),
    ("en-037", "en",
     "The workshop on 2024-09-01 clarified the ethics procedure.",
     [("2024-09-01", "DATE")]),

    ("en-019", "en",
     "The rubric is available at https://example.org/projects/rubric.pdf online.",
     [("https://example.org/projects/rubric.pdf", "URL")]),
    ("en-020", "en",
     "See www.example.edu/guidelines for formatting rules.",
     [("www.example.edu/guidelines", "URL")]),

    ("en-021", "en",
     "You can follow the project updates at @demo_handle_02 on the platform.",
     [("@demo_handle_02", "HANDLE")]),
    ("en-022", "en",
     "My supervisor tagged @demo_handle_01 in the shared feedback document.",
     [("@demo_handle_01", "HANDLE")]),

    ("en-023", "en",
     "The course QZX90417 covered the statistics I needed for chapter 3.",
     [("QZX90417", "COURSE_CODE")]),
    ("en-024", "en",
     "Enrolment in BUS 2050 helped me frame the research question.",
     [("BUS 2050", "COURSE_CODE")]),
    ("en-025", "en",
     "I struggled with MAN-1234A until the tutor explained the model.",
     [("MAN-1234A", "COURSE_CODE")]),

    ("en-026", "en",
     "The MSc programme prepared me well for a quantitative dissertation.",
     [("MSc", "PROGRAM")]),
    ("en-027", "en",
     "After my BSc I decided to pursue an MRes in the same department.",
     [("BSc", "PROGRAM"), ("MRes", "PROGRAM")]),
    ("en-042", "en",
     "The PhD cohort met every Tuesday to discuss draft chapters.",
     [("PhD", "PROGRAM")]),

    ("nl-001", "nl",
     "De begeleiding door Dr. Jan de Vries was zeer behulpzaam.",
     [("Jan de Vries", "NAME")]),
    ("nl-002", "nl",
     "Ik heb mijn verslag besproken met professor Anneke van der Linden.",
     [("Anneke van der Linden", "NAME")]),
    ("nl-003", "nl",
     "Je kunt mij bereiken op j.dejong@example.org voor vragen.",
     [("j.dejong@example.org", "EMAIL")]),
    ("nl-004", "nl",
     "Mijn studentnummer is 471852 en staat op het voorblad.",
     [("471852", "ID")]),
    ("nl-005", "nl",
     "Bel het secretariaat op 0161 496 0123 voor een afspraak.",
     [("0161 496 0123", "PHONE")]),
    ("nl-006", "nl",
     "Het onderzoek vond plaats in Utrecht en Den Haag afgelopen jaar.",
     [("Utrecht", "LOCATION"), ("Den Haag", "LOCATION")]),
    ("nl-007", "nl",
     "Ik liep stage bij de Brightwater Bank tijdens het schrijven van mijn verslag.",
     [("Brightwater Bank", "ORG")]),
    ("nl-008", "nl",
     "De presentatie staat gepland op 12 juni 2024 in de ochtend.",
     [("12 juni 2024", "DATE")]),
    ("nl-009", "nl",
     "Het vak QZX93052 gaf mij de basis voor mijn analyse.",
     [("QZX93052", "COURSE_CODE")]),
    ("nl-010", "nl",
     "De opmerkingen van Van den Boom waren kritisch maar terecht.",
     [("Van den Boom", "NAME")]),
    ("nl-011", "nl",
     "Kijk op https://example.org/verslag voor de richtlijnen.",
     [("https://example.org/verslag", "URL")]),
    ("nl-012", "nl",
     "Mijn begeleider was M. Bakker gedurende het hele traject.",
     [("M. Bakker", "NAME")]),

    ("de-001", "de",
     "Die Betreuung durch Dr. Lena Hartmann war sehr hilfreich.",
     [("Lena Hartmann", "NAME")]),
    ("de-002", "de",
     "Ich habe meinen Bericht mit Professor Jonas von Albrecht besprochen.",
     [("Jonas von Albrecht", "NAME")]),
    ("de-003", "de",
     "Sie erreichen mich unter l.becker@example.org bei Fragen.",
     [("l.becker@example.org", "EMAIL")]),
    ("de-004", "de",
     "Meine Matrikelnummer ist 583914 und steht auf dem Deckblatt.",
     [("583914", "ID")]),
    ("de-005", "de",
     "Rufen Sie das Sekretariat unter +49 30 23125 456 an.",
     [("+49 30 23125 456", "PHONE")]),
    ("de-006", "de",
     "Die Studie fand im letzten Jahr in Leipzig und Freiburg statt.",
     [("Leipzig", "LOCATION"), ("Freiburg", "LOCATION")]),

    ("neg-en-001", "en",
     "The literature review took longer than I expected to finish.", []),
    ("neg-en-002", "en",
     "Overall the feedback was clear and helped me improve the structure.", []),
    ("neg-en-003", "en",
     "I found the theoretical framework difficult but ultimately rewarding.", []),
    ("neg-en-004", "en",
     "The methodology section required several rounds of revision.", []),
    ("neg-en-005", "en",
     "My supervisor encouraged me to read more broadly on the topic.", []),
    ("neg-en-006", "en",
     "The results did not fully support the original hypothesis.", []),
    ("neg-en-007", "en",
     "Time management was my biggest challenge during the project.", []),
    ("neg-en-008", "en",
     "The presentation went smoothly and the questions were fair.", []),
    ("neg-en-009", "en",
     "I would recommend starting the data collection much earlier.", []),
    ("neg-en-010", "en",
     "The writing process taught me to value concise arguments.", []),
    ("neg-nl-001", "nl",
     "De literatuurstudie kostte meer tijd dan ik had verwacht.", []),
    ("neg-nl-002", "nl",
     "De feedback was duidelijk en heeft mij goed geholpen.", []),
    ("neg-nl-003", "nl",
     "Het theoretisch kader was lastig maar uiteindelijk waardevol.", []),
    ("neg-de-001", "de",
     "Die Literaturrecherche hat mehr Zeit gekostet als erwartet.", []),
    ("neg-de-002", "de",
     "Das Feedback war klar und hat mir sehr geholfen.", []),
]


def _offsets(text: str, pii: list[tuple[str, str]]) -> list[dict]:
    spans: list[dict] = []
    cursor = 0
    for surface, label in pii:
        idx = text.index(surface, cursor)
        spans.append({"start": idx, "end": idx + len(surface), "label": label})
        cursor = idx + len(surface)
    return spans


def build_records() -> list[dict]:
    records: list[dict] = []
    seen: set[str] = set()
    for doc_id, lang, text, pii in DATA:
        if doc_id in seen:
            raise ValueError(f"duplicate id: {doc_id}")
        seen.add(doc_id)
        try:
            spans = _offsets(text, pii)
        except ValueError as exc:
            raise ValueError(f"{doc_id}: surface not found in text ({exc})") from exc
        records.append({"id": doc_id, "text": text, "lang": lang, "spans": spans})
    return records


def default_output() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "detection_gold.jsonl"


def main() -> None:
    records = build_records()
    out = default_output()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    from benchmark.detection.gold import load_gold

    docs = load_gold(out)
    n_spans = sum(len(d.spans) for d in docs)
    n_neg = sum(1 for d in docs if not d.spans)
    n_nl = sum(1 for d in docs if d.lang == "nl")
    n_de = sum(1 for d in docs if d.lang == "de")
    print(
        f"wrote {len(docs)} docs, {n_spans} spans "
        f"({n_neg} negatives, {n_nl} Dutch, {n_de} German) -> {out}"
    )


if __name__ == "__main__":
    main()
