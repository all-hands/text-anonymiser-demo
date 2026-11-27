#!/usr/bin/env python3
"""Build the demo corpus in ``demo/`` from its templates (fixed seed).

Sources (``demo/source/``):

* ``comments.jsonl``: one template per line,
  ``{"id", "lang", "people", "themes", "text", "paraphrase"}``. ``text`` is a
  feedback comment whose personal details are slots (below); ``paraphrase`` is
  its PII-free rewrite, which the demo LLM backend replays; ``themes`` is a
  list of ``[theme, subtheme]`` pairs from ``themes.json``; ``people`` maps
  each person slot used (``P1``..``P4``) to ``f``, ``m`` or ``x`` (picks the
  first-name pool, so pronouns in the text fit).
* ``themes.json``: the theme taxonomy with each theme's summary and
  recommendations, the precomputed aggregation the demo replays.

Slots: ``{P1}`` full name, ``{P1.first}``, ``{P1.last}``, ``{P1.email}``;
``{SID}``/``{SID2}`` student numbers, ``{EID}``/``{EID2}`` employee numbers,
``{PHONE}``/``{PHONE2}``, ``{IBAN}``, ``{ADDRESS}``/``{ADDRESS2}``.

Every filled value is fictional by construction: names are drawn from the
invented pools below (each person once), e-mail domains are the reserved
``example.*`` names (RFC 2606), phone numbers come from the ranges set aside
for drama (UK 07700 900xxx, US 555-01xx), IBANs use the bank code ``DEMO``,
and streets are invented.

Outputs (byte-for-byte reproducible; ``--check`` fails when they are stale):
``demo/sample_comments.txt``, ``demo/paraphrases.json``, ``demo/aggregate.json``.

Usage::

    python scripts/make_demo_comments.py            # rebuild demo/
    python scripts/make_demo_comments.py --check    # fail if demo/ is stale
    python scripts/make_demo_comments.py --check-batch FILE.jsonl
                                                    # validate new templates
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
SOURCE = DEMO / "source"
SEED = 20261121

LANGS = ("en", "de", "nl", "fr", "es", "it", "pt")

FIRST = {
    "f": [
        "Adaeze", "Aino", "Alba", "Anahera", "Ayla", "Beatriz", "Brígida", "Carys",
        "Chiara", "Dalia", "Elif", "Emeka", "Esmée", "Fionnuala", "Freya", "Gaia",
        "Greta", "Hanne", "Ifeoma", "Ilse", "Inara", "Isolde", "Jovana", "Keziah",
        "Leocádia", "Liesel", "Mabli", "Marisol", "Mireille", "Nadia", "Nkechi",
        "Noor", "Odile", "Orla", "Paloma", "Perpetua", "Rosalind", "Saoirse",
        "Seren", "Solveig", "Tamsin", "Thandiwe", "Valeska", "Wilhelmina", "Ximena",
        "Yara", "Zainab", "Zeynep",
    ],
    "m": [
        "Abelard", "Ademola", "Anselm", "Aurelio", "Bartholomew", "Benedikt", "Caspian",
        "Cillian", "Dariusz", "Desmond", "Eamon", "Evander", "Fabrizio", "Florian",
        "Gideon", "Gwilym", "Hallvard", "Ignatius", "Ivo", "Joaquim", "Kofi",
        "Lazlo", "Leopold", "Lorcan", "Marek", "Matteus", "Nikodem", "Obinna",
        "Octavio", "Pascal", "Quillon", "Rafferty", "Renzo", "Rhodri", "Sebastião",
        "Silvano", "Stellan", "Tadeusz", "Thibault", "Ulrich", "Vasco", "Wendell",
        "Wystan", "Xavier", "Yusuf", "Zoltan",
    ],
    "x": [
        "Ari", "Avery", "Brin", "Corin", "Dallin", "Emery", "Eske", "Finley",
        "Jules", "Kai", "Lior", "Marlo", "Nico", "Oakley", "Quinn", "Remy",
        "Rowan", "Sasha", "Teo", "Wren",
    ],
}

LAST = [
    "Abernethy", "Adebayo", "Albrechtsen", "Amberley", "Arrowsmith", "Ashdown",
    "Balogun", "Bellweather", "Blackwood", "Brightwater", "Calloway", "Castellanos",
    "Coldridge", "Dalgleish", "Delacroix", "Drummond", "Eastwick", "Ellery",
    "Fairbrother", "Falconer", "Fenwright", "Galloway", "Garnier", "Greystoke",
    "Halvorsen", "Hartigan", "Hollinshead", "Iwobi", "Jacobsen", "Kettering",
    "Kowalewski", "Lachance", "Larkspur", "Lindqvist", "Lowenthal", "Marchetti",
    "Merriweather", "Moreau", "Nakamura", "Northcott", "Nwosu", "Oyelowo",
    "Pellegrini", "Penhaligon", "Quarrington", "Ravensworth", "Rosenquist",
    "Saltonstall", "Silvermoon", "Stanhope", "Strzelecki", "Tavernier", "Thistlewood",
    "Underhill", "Valcourt", "Vandermeer", "Wainwright", "Westergaard", "Whitlock",
    "Yamamura", "Zelenko", "Zabriskie",
]

EMAIL_DOMAINS = [
    "example.org", "example.com", "example.net", "example.edu",
    "mail.example.org", "students.example.edu", "staff.example.edu",
]

STREETS = {
    "en": (["Mercer", "Lantern", "Thornbury", "Quayside", "Oakfield", "Willowbank",
            "Ashgrove", "Marlow", "Fenwick", "Bramble", "Caxton", "Elmstead",
            "Kestrel", "Juniper", "Sorrel", "Larchmont"],
           ["Street", "Road", "Lane", "Terrace", "Mews", "Avenue", "Close", "Crescent"]),
    "de": (["Kranich", "Linden", "Birken", "Ahorn", "Holunder", "Möwen", "Falken",
            "Distel", "Eschen", "Kiebitz"], ["weg", "straße", "allee", "ring"]),
    "nl": (["Linden", "Wilgen", "Esdoorn", "Merel", "Reiger", "Kievit", "Berken",
            "Hazel"], ["straat", "laan", "gracht", "hof", "pad"]),
    "fr": (["des Tilleuls", "des Hirondelles", "des Peupliers", "des Glycines",
            "des Vignes", "du Moulin-Vert"], ["rue", "avenue", "allée"]),
    "es": (["Los Olmos", "Las Acacias", "La Brisa", "El Mirador", "Los Almendros"],
           ["Calle", "Avenida", "Paseo"]),
    "it": (["dei Tigli", "delle Rondini", "dei Mandorli", "del Campanile",
            "delle Ginestre"], ["Via", "Viale", "Vicolo"]),
    "pt": (["das Acácias", "do Salgueiro", "das Gaivotas", "dos Loureiros",
            "da Fonte Nova"], ["Rua", "Avenida", "Travessa"]),
}

IBAN_COUNTRY = {"en": "GB"}

_SLOT = re.compile(
    r"\{(P[1-4](?:\.(?:first|last|email))?|SID2?|EID2?|PHONE2?|IBAN|ADDRESS2?)\}"
)
_BRACE = re.compile(r"[{}]")
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
_GENDERS = {"f", "m", "x"}

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?:\+\d[\d -]{7,}|\b0\d{4} ?\d{6}\b|\b\d{3}-\d{3,4}\b)")
_NUMBER_ID = re.compile(r"\b[SE]-\d{3,}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,}")
_HANDLE = re.compile(r"@\w{3,}")
_LITERAL_IBAN = re.compile(r"\b[A-Z]{2}\d{2} [A-Z]{4}(?: \d{4}){2,}")
_LONG_DIGITS = re.compile(r"\d{4,}")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise SystemExit(f"{path}:{n}: not JSON ({exc})") from exc
    return rows


def load_themes() -> list[dict]:
    return json.loads((SOURCE / "themes.json").read_text(encoding="utf-8"))["themes"]


def _taxonomy(themes: list[dict]) -> dict[str, set[str]]:
    return {t["name"]: set(t["subthemes"]) for t in themes}


def validate_entry(row: dict, taxonomy: dict[str, set[str]]) -> list[str]:
    errs: list[str] = []
    rid = row.get("id", "?")
    keys = {"id", "lang", "people", "themes", "text", "paraphrase"}
    if set(row) != keys:
        errs.append(f"{rid}: keys must be exactly {sorted(keys)}, got {sorted(row)}")
        return errs
    if not isinstance(rid, str) or not _ID.match(rid):
        errs.append(f"{rid}: id must match {_ID.pattern}")
    if row["lang"] not in LANGS:
        errs.append(f"{rid}: lang must be one of {LANGS}")
    text, para = row["text"], row["paraphrase"]
    for name, value in (("text", text), ("paraphrase", para)):
        if not isinstance(value, str) or not value.strip():
            errs.append(f"{rid}: {name} must be a non-empty string")
            return errs
        if "\n" in value or "\r" in value or "\t" in value:
            errs.append(f"{rid}: {name} must be one line without tabs")
        if value != value.strip():
            errs.append(f"{rid}: {name} has leading/trailing whitespace")
    words = len(text.split())
    if not 12 <= words <= 220:
        errs.append(f"{rid}: text has {words} words (12..220)")
    stray = re.findall(r"\{[^{}]*\}?|\}", _SLOT.sub("", text))
    if stray:
        errs.append(f"{rid}: unknown slot or stray brace in text: {', '.join(sorted(set(stray)))}")
    used = {m.group(1).split(".")[0] for m in _SLOT.finditer(text) if re.match(r"P\d", m.group(1))}
    people = row["people"]
    if not isinstance(people, dict) or set(people) != used:
        errs.append(f"{rid}: people must declare exactly the person slots used {sorted(used)}")
    elif any(g not in _GENDERS for g in people.values()):
        errs.append(f"{rid}: people values must be f, m or x")
    if not str(rid).startswith("orig-"):
        bare = _SLOT.sub(" ", text)
        for rx, what in ((_EMAIL, "e-mail"), (_PHONE, "phone"), (_NUMBER_ID, "S-/E- number"),
                         (_IBAN, "IBAN"), (_LITERAL_IBAN, "IBAN")):
            if rx.search(bare):
                errs.append(f"{rid}: literal {what} in text (use a slot): {rx.search(bare).group(0)!r}")
    if _BRACE.search(para):
        errs.append(f"{rid}: paraphrase must not contain slots or braces")
    for rx, what in ((_EMAIL, "e-mail"), (_PHONE, "phone"), (_NUMBER_ID, "S-/E- number"),
                     (_IBAN, "IBAN"), (_HANDLE, "@handle"), (_LONG_DIGITS, "4+ digit number")):
        if rx.search(para):
            errs.append(f"{rid}: paraphrase contains a {what}: {rx.search(para).group(0)!r}")
    pairs = row["themes"]
    if not isinstance(pairs, list) or not pairs:
        errs.append(f"{rid}: themes must be a non-empty list of [theme, subtheme] pairs")
    else:
        for pair in pairs:
            if (not isinstance(pair, list) or len(pair) != 2
                    or pair[0] not in taxonomy or pair[1] not in taxonomy[pair[0]]):
                errs.append(f"{rid}: unknown [theme, subtheme] pair {pair!r}")
    return errs


def _ascii(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _iban(country: str, bban: str) -> str:
    rearranged = bban + country + "00"
    digits = "".join(str(int(c, 36)) for c in rearranged)
    check = 98 - int(digits) % 97
    raw = f"{country}{check:02d}{bban}"
    return " ".join(raw[i:i + 4] for i in range(0, len(raw), 4))


class Filler:
    def __init__(self, seed: int = SEED) -> None:
        self.rng = random.Random(seed)
        self.used_names: set[tuple[str, str]] = set()
        self.used_numbers: set[str] = set()
        self.used_firsts: set[str] = set()
        self.people: list[tuple[str, str]] = []

    def _unique_number(self, make) -> str:
        while True:
            value = make()
            if value not in self.used_numbers:
                self.used_numbers.add(value)
                return value

    def person(self, gender: str) -> tuple[str, str]:
        pool = FIRST[gender]
        while True:
            first = self.rng.choice(pool)
            fresh = [f for f in pool if f not in self.used_firsts]
            if fresh and first not in fresh:
                continue
            last = self.rng.choice(LAST)
            if self.rng.random() < 0.3:
                other = self.rng.choice(LAST)
                if other != last:
                    last = f"{last}-{other}"
            if (first, last) in self.used_names:
                continue
            self.used_names.add((first, last))
            self.used_firsts.add(first)
            self.people.append((first, last))
            return first, last

    def email(self, first: str, last: str) -> str:
        f, ln = _ascii(first).lower(), _ascii(last).lower().replace("-", "")
        style = self.rng.randrange(4)
        local = [f"{f}.{ln}", f"{f[0]}{ln}", f"{f}_{ln}", f"{f}.{ln}{self.rng.randrange(10, 99)}"][style]
        return f"{local}@{self.rng.choice(EMAIL_DOMAINS)}"

    def sid(self) -> str:
        return self._unique_number(lambda: f"S-{self.rng.randrange(10000, 99999)}")

    def eid(self) -> str:
        return self._unique_number(lambda: f"E-{self.rng.randrange(10000, 99999)}")

    def phone(self, lang: str) -> str:
        def make() -> str:
            if self.rng.random() < 0.25:
                return f"+1 {self.rng.randrange(201, 989)}-555-01{self.rng.randrange(0, 100):02d}"
            n = self.rng.randrange(0, 1000)
            if lang == "en" and self.rng.random() < 0.5:
                return f"07700 900{n:03d}"
            return f"+44 7700 900{n:03d}"
        return self._unique_number(make)

    def iban(self, lang: str) -> str:
        def make() -> str:
            if IBAN_COUNTRY.get(lang) == "GB":
                return _iban("GB", "DEMO" + "".join(str(self.rng.randrange(10)) for _ in range(14)))
            return _iban("IE", "DEMO9000" + "".join(str(self.rng.randrange(10)) for _ in range(10)))
        return self._unique_number(make)

    def address(self, lang: str) -> str:
        names, kinds = STREETS[lang]
        name, kind, n = self.rng.choice(names), self.rng.choice(kinds), self.rng.randrange(2, 120)
        if lang == "en":
            return f"{n} {name} {kind}"
        if lang in ("de", "nl"):
            return f"{name}{kind} {n}"
        if lang == "fr":
            return f"{n} {kind} {name}"
        return f"{kind} {name} {n}" if lang != "es" else f"{kind} {name}, {n}"

    def fill(self, row: dict) -> str:
        people = {slot: self.person(g) for slot, g in sorted(row["people"].items())}
        emails = {slot: self.email(*p) for slot, p in people.items()}
        cache: dict[str, str] = {}
        lang = row["lang"]

        def value(token: str) -> str:
            if re.match(r"P\d", token):
                slot, _, part = token.partition(".")
                first, last = people[slot]
                return {"": f"{first} {last}", "first": first, "last": last,
                        "email": emails[slot]}[part]
            if token not in cache:
                base = token.rstrip("2")
                cache[token] = {
                    "SID": self.sid, "EID": self.eid, "IBAN": lambda: self.iban(lang),
                    "PHONE": lambda: self.phone(lang), "ADDRESS": lambda: self.address(lang),
                }[base]()
            return cache[token]

        return _SLOT.sub(lambda m: value(m.group(1)), row["text"])


def _shingle_clashes(texts: list[str], limit: float = 0.35) -> list[str]:
    sys.path.insert(0, str(ROOT))
    from anonymizer.llm.demo_backend import _shingles

    sh = [_shingles(t) for t in texts]
    clashes = []
    for i, j in itertools.combinations(range(len(sh)), 2):
        if sh[i] and sh[j]:
            dice = 2 * len(sh[i] & sh[j]) / (len(sh[i]) + len(sh[j]))
            if dice >= limit:
                clashes.append(f"templates {i + 1} and {j + 1} are too similar (dice {dice:.2f})")
    return clashes


def build(rows: list[dict], themes: list[dict]) -> dict[str, str]:
    filler = Filler()
    lines = [filler.fill(r) for r in rows]
    paraphrases = [r["paraphrase"] for r in rows]
    out_themes = []
    for theme in themes:
        idx = sorted({i for i, r in enumerate(rows, 1) for t, _ in r["themes"] if t == theme["name"]})
        if not idx:
            continue
        subs = []
        for sub in theme["subthemes"]:
            sidx = sorted({i for i, r in enumerate(rows, 1) for t, s in r["themes"]
                           if t == theme["name"] and s == sub})
            if sidx:
                subs.append({"name": sub, "source_indices": sidx})
        out_themes.append({
            "name": theme["name"],
            "summary": theme["summary"],
            "subthemes": subs,
            "recommendations": theme["recommendations"],
            "comment_count": len(idx),
            "source_indices": idx,
        })
    return {
        "sample_comments.txt": "\n".join(lines) + "\n",
        "paraphrases.json": json.dumps(paraphrases, ensure_ascii=False, indent=2) + "\n",
        "aggregate.json": json.dumps({"themes": out_themes}, ensure_ascii=False, indent=2) + "\n",
    }


def fictional_names(rows: list[dict]) -> set[str]:
    filler = Filler()
    for r in rows:
        filler.fill(r)
    parts: set[str] = set()
    for first, last in filler.people:
        parts.add(first)
        parts.update(last.split("-"))
    return parts


def check_all(rows: list[dict], themes: list[dict]) -> list[str]:
    taxonomy = _taxonomy(themes)
    errs = [e for r in rows for e in validate_entry(r, taxonomy)]
    ids = [r.get("id") for r in rows]
    errs += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for t in themes:
        if not t.get("summary", "").strip() or not t.get("recommendations"):
            errs.append(f"theme {t['name']!r}: summary and recommendations are required")
    if errs:
        return errs
    errs += _shingle_clashes([r["text"] for r in rows])
    names = fictional_names(rows)
    blobs = [r["paraphrase"] for r in rows] + [
        json.dumps({k: t[k] for k in ("summary", "recommendations")}, ensure_ascii=False)
        for t in themes]
    for blob in blobs:
        for n in names:
            if len(n) > 2 and re.search(rf"\b{re.escape(n)}\b", blob):
                errs.append(f"fictional name {n!r} leaks into a paraphrase or theme text: {blob[:60]!r}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if demo/ differs from a rebuild")
    ap.add_argument("--check-batch", type=Path, metavar="FILE",
                    help="validate new templates against the taxonomy and the existing corpus")
    args = ap.parse_args(argv)
    themes = load_themes()
    rows = load_jsonl(SOURCE / "comments.jsonl")

    if args.check_batch:
        batch = load_jsonl(args.check_batch)
        taxonomy = _taxonomy(themes)
        errs = [e for r in batch for e in validate_entry(r, taxonomy)]
        known = {r["id"] for r in rows}
        errs += [f"{r.get('id')}: id already used" for r in batch if r.get("id") in known]
        if not errs:
            clashes = _shingle_clashes([r["text"] for r in rows + batch])
            errs += [c + " (numbers count the corpus first, then this batch)" for c in clashes]
        if not errs:
            filler_names = fictional_names(rows + batch)
            for r in batch:
                for n in filler_names:
                    if len(n) > 2 and re.search(rf"\b{re.escape(n)}\b", r["paraphrase"]):
                        errs.append(f"{r['id']}: name {n!r} in paraphrase")
        for e in errs:
            print(e)
        print(f"{len(batch)} templates, {len(errs)} problems")
        return 1 if errs else 0

    errs = check_all(rows, themes)
    if errs:
        for e in errs:
            print(e)
        return 1
    files = build(rows, themes)
    stale = [n for n, body in files.items()
             if not (DEMO / n).is_file() or (DEMO / n).read_text(encoding="utf-8") != body]
    if args.check:
        for n in stale:
            print(f"demo/{n} is stale: run scripts/make_demo_comments.py")
        return 1 if stale else 0
    for n in stale:
        (DEMO / n).write_text(files[n], encoding="utf-8")
    print(f"{len(rows)} comments; wrote {', '.join(stale) or 'nothing (up to date)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
