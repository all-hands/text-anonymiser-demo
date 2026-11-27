# Text Anonymiser demo: user guide

This guide takes you through the demo from start to finish. You load some
feedback text, anonymise it, review the comments that are still identifying,
and download the results. It describes how the demo behaves on its server.

## What the demo is

Text Anonymiser finds personal details in free-text comments, such as names,
e-mail addresses, phone numbers, student or employee numbers and course codes.
It replaces them with placeholders. It can also flag comments that still
identify someone, rewrite them in a neutral voice, or summarise them by theme.

The demo runs in **demo mode**:

- Every text you can start from is invented.
- The language model steps are simulated by a built-in, rule-based backend.
  No model, API key or password is needed.
- Some detection engines show results that were computed in advance for the
  demo texts (see step 3).

When you try your own text, use invented examples. The server processes what
you paste or upload, so do not send real personal data.

## 1. Load the text

The page opens with a demo text already loaded. A notice says
**Demo mode: fictional sample data loaded**. You can run it straight away.

Under **Demo text set** you can choose one of seven sets:

| Set | Texts | What it contains |
|---|---|---|
| Course feedback | 150 | Course and campus feedback in seven languages |
| Dissertation feedback | 30 | Supervisor comments on dissertation drafts |
| E-mails | 30 | Short and long e-mails with signatures, quotes, phone numbers and addresses |
| Meeting notes | 25 | Minutes with attendee lists, initials and case numbers |
| Support tickets | 30 | Helpdesk tickets with usernames, device names and numbers |
| Reference letters | 20 | Long letters of recommendation with signature blocks |
| Tricky cases | 40 | Names that are common words, nicknames, spelled-out e-mails and texts in several languages |

To use your own text instead, do either of these:

- **Paste** text under *Or paste your own text (one comment per line)*. Each
  line is one comment. Pasted text replaces the demo set.
- **Upload** a file: a `.txt` file (one comment per line), a `.docx` file (one
  paragraph per comment) or an `.xlsx` file (one row per comment). An upload
  replaces both the set and any pasted text.

One file may be up to 50 MB in the provided container image (5 MB when you run
the app outside it; the operator sets this with `MAX_UPLOAD_MB`), and one run may
process up to 2,000,000 characters in total. Split a larger input into parts and run them one by one.

## 2. Choose the protection level

Under **Protection level** choose one of four options. **Redact** is the default.

- **Redact** replaces names, e-mail addresses, phone numbers and other direct
  identifiers with typed placeholders such as `[NAME]` or `[EMAIL]`. This
  lowers the risk. It is not full anonymisation, because writing style and
  combinations of details can still identify an author.
- **Flag** redacts in the same way, then gives each comment a
  re-identification risk score from 0 to 1. Comments at or above the risk
  threshold (0.6 by default, under **Risk scoring**) are listed for human
  review in step 6. The score is the higher of a heuristic score and a
  language-model score. In the demo the language-model score is simulated:
  it is min(0.15 + 0.05 × placeholders, 0.6), a fixed function of how many
  placeholders the comment holds, not a judgement of its content. The score
  is a triage aid, not a verdict that a comment is safe to publish.
- **Paraphrase** redacts, then rewrites each comment in a neutral, generic
  voice to remove a distinctive style. In the demo, only the 150 course
  feedback comments have rewrites written in advance. The other sets and
  your own text are reworded by a simple rule-based simulator, not by a real
  language model.
- **Aggregate** publishes no individual comment. It produces themes,
  subthemes and recommendations across all the comments, as a JSON file.
  In the demo, only the course feedback set has themes written in advance;
  other text is grouped by simple keyword rules.

A short explanation of the chosen level appears under the options.

## 3. Choose detection and model

- **Detection mode** (under *Detection mode* in the sidebar):
  - **Strict** (the default) finds names, e-mails, IDs (including
    letter-prefixed ones such as `S-48722`), initials, phone numbers, URLs,
    handles, IBANs, UK National Insurance numbers, numeric dates such as
    `2026-07-10`, organisations and locations. Street addresses and
    written-out dates such as "10 July" are found only by an engine that
    tags them.
  - **Academic** also finds course codes, programme names, degree
    abbreviations and academic years.
  - **Basic (names + obvious identifiers)** finds only names, e-mails, numeric
    and letter-prefixed IDs, IBANs, UK National Insurance numbers and
    initials. It gives fewer false alarms, but phones, dates, URLs and places
    are left in.
- **Gender anonymisation** (off by default) replaces gendered third-person
  pronouns such as *he*, *she*, *him* and *her*.
- **Model** chooses the detection engine. Under *Model type*, **spaCy NER** is
  the default. GLiNER and Presidio appear only when the server offers them.
  - Options marked *precomputed, demo texts only* were run in advance on the
    demo texts, so their results appear at once. They cannot run on other
    text on this server. For your own text, choose an installed spaCy model
    or *Regex only (no model)*. These run live on any text.
  - **Auto-detect language** picks a spaCy model for the language your text is
    written in, where the server has one installed. The English models
    mis-tag ordinary words in other languages, so for non-English text use
    this or **Basic**.

Every option applies to every run, including the precomputed ones. The
precomputed step covers only the NER part of detection. The pattern
detectors, replacement, the protection level, the whitelist and the output
pages all run live, so one result can mix replayed NER, live patterns and a
simulated language-model step. Replay applies to the app in demo mode, as the
provided container image runs it. When the models are installed, the app
runs them live on text it has no replay for, and the command-line tool
(`anonymize.py`) always runs them live.

## 4. Check the placeholders and the whitelist

Under **Replacement tokens** you can change the placeholder for each kind of
detail. The defaults are:

| Kind | Placeholder | Kind | Placeholder |
|---|---|---|---|
| NAME | `[NAME]` | DATE | `[DATE]` |
| EMAIL | `[EMAIL]` | PHONE | `[PHONE]` |
| ID | `[ID]` | URL | `[URL]` |
| ORG | `[ORG]` | HANDLE | `[HANDLE]` |
| LOCATION | `[LOCATION]` | PROGRAM | `[PROGRAM]` |
| COURSE_CODE | `[COURSE_CODE]` | DEMOGRAPHIC | `[DEMOGRAPHIC]` |
| PRONOUN | `[PRONOUN]` | | |

Under **Whitelist**, turn on *Enable whitelist* and list the words that must
not be redacted. Matching ignores case and works on whole words only.

## 5. Run it

Press **Run**. A progress bar reports each file as it is redacted, for example
*Redacting ...: 40/150 lines*. Results appear below the controls. When you
upload several files, each file has its own tab.

## 6. Read the results

Every run shows:

- **Redactions by type**: how many placeholders of each kind were applied.
- **Top redacted terms**: the most common redacted words. Under **Report** you
  can change how many are listed (10 by default).
- **Redacted output**: the text with its placeholders.
- **Download output**: the file, named after your upload and the level. Redact
  gives `<name>_redacted.txt`, Flag gives `<name>_flag.txt`, Paraphrase gives
  `<name>_paraphrase.txt`, and Aggregate gives `<name>_aggregate.json`.
- **Download structured JSON** (Redact, Flag and Paraphrase): the same run as
  a record for each comment.

The results also depend on the level.

**Flag.** *Redacted output + risk scores* shows a table with each comment's
risk score and the reason it was flagged. Under *Human review — flagged
comments* each flagged comment appears with its line number, risk and flags.
For each one, choose:

- **Approve** keeps the redacted line.
- **Edit** replaces the line with the text you type.
- **Suppress** drops the line from the output.

Suppressed lines are counted. **Download reviewed output** saves the text with
your decisions applied, as `<name>_reviewed.txt`.

**Paraphrase.** *Side-by-side: redacted vs. paraphrased* shows each comment
before and after the rewrite. *Full paraphrased output* holds the whole text.

**Aggregate.** *Aggregated theme summaries* gives one block per theme, with
the number of comments, its subthemes and its recommendations. *Show source
comments per theme* (off by default) reveals the redacted comments behind each
theme, so you can check the interpretation. The exact per-theme and
per-subtheme counts it shows are not protected by differential privacy, even
when DP is on: only the counts in the theme blocks and the JSON file are
noised. Do not copy them into anything you share. *Raw JSON output* shows the
structured result.

## 7. Redaction key (optional)

Under **Report** in the sidebar, turn on **Build redaction key**. The results
then include a **Redaction Key** table. It links each placeholder to the
original word, for example `NAME_01` to one name. It can be downloaded as
**Download redaction key (JSON)**.

The key holds the personal details themselves. Keep it apart from the
anonymised output, and share only the output. The app shows the key in the
browser session and does not print or log it.

## 8. Provenance and RoPA (optional)

Under **Provenance & compliance** in the sidebar you can ask for two records:

- **Generate PROV-O provenance** adds a `.prov.json` record. It holds the
  SHA-256 hash of the input, the pipeline settings, the time of the run and the
  protection level.
- **Generate GDPR Article 30 RoPA** adds a `.ropa.json` draft of a record of
  processing activities. Fill in the organisation details first, because the
  draft uses them. Check the draft before you rely on it.

## 9. The other pages

After a run, the sidebar lists three more pages:

- **Comparison** shows the original and the anonymised comments side by side,
  with the differences marked.
- **Heuristic Privacy Diagnostics** charts the redacted output: group sizes,
  re-identification risk, a flag co-occurrence heatmap and a privacy-utility
  trade-off. These are heuristic measures, not formal guarantees.
- **Glossary** explains the terms used in the app.

## 10. What the demo does not show

- The language model steps are simulated. The rewrites and themes for the
  150 course feedback comments come from files written in advance. The other
  demo sets and your own text get a simple rule-based rewrite or grouping. The
  simulated risk score depends only on the number of placeholders. A real
  model would give different wording and scores.
- The precomputed detections cover only the demo texts.
- These texts are a demonstration, not a benchmark. Do not judge the tool's
  accuracy on them alone.
- Redaction lowers the risk of identification but does not remove it. Read
  the output, and review the flagged comments, before you share anything.

The source code is licensed under AGPL-3.0-or-later. See `LICENSE`. The
README explains how to run the demo on your own machine.
