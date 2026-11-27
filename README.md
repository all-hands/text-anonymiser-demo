# Text Anonymiser — demo

This repository is the **demo edition** of Text Anonymiser, a tool that
anonymises free-text feedback (course evaluations, staff surveys, employee
comments) before it is shared or analysed. It detects personal details,
replaces them with placeholders, and can paraphrase or aggregate the
comments to reduce the risk that individual authors are recognised.

The demo starts in **demo mode** (the `DEMO_MODE` file at the root): the app
offers seven sets of fictional texts (325 in all), replays detections that
the larger models computed for them in advance, and simulates the LLM inside
the app, so every protection level runs offline on a small CPU-only server,
without Ollama, an API key or a password.

**Everything in the demo corpus is invented.** All demo texts and people are
generated. Names are drawn from pools of ordinary given names and surnames, so
a combination may coincide with a real person's name. E-mail addresses use the reserved `example.*` domains, phone numbers come from
the ranges set aside for fiction (UK 07700 900xxx, US 555-01xx), bank accounts
use the bank code `DEMO`, and the streets, buildings, course codes and
companies do not exist.

> **Limitation.** Automatic redaction misses things: unusual identifiers,
> details the detectors were not built for, and context that points to one
> person. Review every output before you share it. See
> [SECURITY.md](SECURITY.md) for what the tool does and does not protect
> against.

## Run it

With Podman:

```bash
podman build --format docker -t localhost/text-anonymiser-demo .
podman run --rm -p 127.0.0.1:8501:8501 --read-only --tmpfs /tmp \
  --cap-drop=ALL --security-opt no-new-privileges localhost/text-anonymiser-demo
```

With Docker:

```bash
docker build -f Containerfile -t localhost/text-anonymiser-demo .
docker run --rm -p 127.0.0.1:8501:8501 --read-only --tmpfs /tmp \
  --cap-drop=ALL --security-opt no-new-privileges localhost/text-anonymiser-demo
```

Then open http://127.0.0.1:8501.

Or from a Python 3.12 or 3.13 virtualenv. The full install has the app, the
spaCy models and the other optional dependencies:

```bash
pip install -r requirements-dev.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu \
  && pip install -e . --no-deps
streamlit run streamlit_app.py
```

The light install is enough for the test suite and the command-line tool with
regex detection (no app, no models; the tests that need them skip
themselves):

```bash
pip install -r requirements-light.txt && pip install -e . --no-deps
python -m pytest -q
```

## What to try

The [user guide](USER_GUIDE.md) walks through a full run: loading text,
choosing a protection level, reviewing flagged comments and downloading the
results.

| Level | What it shows on the demo corpus |
|---|---|
| Redact | placeholders for the details the detectors find (below) |
| Flag | redaction plus a re-identification risk score per comment. In the demo the LLM half of the score is simulated: a fixed function of the placeholder count, min(0.15 + 0.05 × placeholders, 0.6), so it says nothing about the comment's content |
| Paraphrase | each comment rewritten in a neutral voice; it can keep details the rewrite did not recognise |
| Aggregate | themes, subthemes and recommendations across the comments |

What **Strict** (the default detection mode) redacts. The patterns work on
any language and need no model: e-mail addresses (including
non-ASCII local parts such as `zoë@example.org`), phone numbers, URLs,
handles, initials, numeric IDs, letter-prefixed IDs such as `S-48722` or
`E-86490` (one to three capital letters, a hyphen, four to ten digits),
IBANs (checksum-validated, any country, spaced or compact), UK National
Insurance numbers (`QQ 12 34 56 A`, spaces optional) and numeric dates
(`2026-07-10`, `10/07/2026`, `10.07.2026`). Names, organisations and places
come from the NER model. Street addresses and written-out dates ("10 July") are
caught only by an NER engine that tags them, so *Regex only* and some models
leave them in. Course codes, programme names, degree abbreviations and
academic years need **Academic**. **Basic** finds only names, e-mails,
numeric and letter-prefixed IDs, IBANs, UK National Insurance numbers and
initials.

Only the course feedback set (150) has authored rewrites and theme
membership: Paraphrase and Aggregate replay those for it. The other demo sets,
and your own text, get the simulator's simple rules: a rule-based rewrite and
a keyword grouping.

Pick a **demo text set** above the Run button: course feedback (150), dissertation
feedback (30), e-mails (30), meeting notes (25), support tickets (30),
reference letters (20) or tricky cases (40: names that are also common
words, initials, nicknames, quoted speech, spelled-out e-mails, and texts in
German, Dutch, French, Spanish, Italian, Portuguese, Greek and mixed
languages). The pattern detectors work in every language. The English NER
models miss names in other languages and also mis-tag ordinary words: on
spaCy Large, Strict turns "um 20 Uhr" into "um 20 [ORG]", "Studentin" into
"[NAME]" and "Mijn naam is Yara Larkspur" into "[NAME] is [NAME]". For
non-English sets choose **Basic** or **Auto-detect language** under *Model*.

Under **Model** you can compare engines on these texts. The larger ones
(spaCy transformer, GLiNER NVIDIA PII and Knowledgator PII, Presidio) are
marked *precomputed, demo texts only*: their NER detections were computed in
advance with the real models (`demo/precomputed/ner_spans.json`, built by
`scripts/build_demo_cache.py`) and are replayed instantly, and the results
say so. Only the NER step is replayed. The pattern detectors, replacement
tokens, gender anonymisation, the whitelist, the levels and the pages run
live on every run, so one result can combine replayed NER, live patterns and
a simulated LLM step.

Paste your own text or upload a file to replace the set. Your text runs live
with *spaCy Large* or *Regex only*; a precomputed-only engine explains that
it covers the demo texts only. LLM levels use the built-in rule-based
simulator.

Replay without live inference holds for the app (`streamlit_app.py`) in demo
mode as the provided container image runs it, where the larger models are not
installed. After the full install above the models are present: the app
then runs an installed model live on text it has no replay for, and the
command-line tool (`anonymize.py`, installed as `text-anonymiser`) always
runs its models live and does not use the replay.

## The demo corpus

`demo/sample_comments.txt`, `demo/paraphrases.json` and `demo/aggregate.json`
are built by `scripts/make_demo_comments.py` (fixed seed) from the templates in
`demo/source/`: each template is a comment whose personal details are slots,
with its anonymised paraphrase and its themes.

```bash
python scripts/make_demo_comments.py           # rebuild demo/
python scripts/make_demo_comments.py --check   # verify demo/ is up to date
```

The other sets (`demo/sets/`) are composed by `scripts/make_demo_sets.py`
(fixed seed) from sentence pools with the same invented people, plus
invented institutions and towns, `.invalid` e-mail domains, UK 020 7946 0xxx
numbers and `QQ` national insurance numbers (a prefix never issued).

```bash
python scripts/make_demo_sets.py --check       # verify demo/sets/ is up to date
```

## Contributing

This repository is a one-way export of the private development repository, and
pull requests are not merged here. Bug reports and questions are welcome as
issues. To report a security problem, see [SECURITY.md](SECURITY.md).

## Licence

AGPL-3.0-or-later (see `LICENSE`). If you host a modified version for others, you
must offer them its source.
