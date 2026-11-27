# Security policy

## Reporting a vulnerability

Do not open a public issue for a vulnerability. Use GitHub's private
vulnerability reporting: the "Report a vulnerability" button under this
repository's Security tab. Include reproduction steps and, where possible, a
minimal failing input. Use synthetic data only, never real personal data.

## What the tool protects against

Text Anonymiser replaces personal details in free text with placeholders, and
can paraphrase, flag or aggregate comments. Its protection is partial, and the
limits below are part of its design.

| Adversary | Resisted? | Notes |
|---|---|---|
| Reader of a redacted comment | Partly | Redaction removes the detected details. Anything the detectors miss, and context such as role, team or events described in the text, stays readable. |
| Reader of a flagged comment | Partly | The re-identification risk score is an estimate. A low score does not prove that a comment is safe. |
| Reader of a paraphrased comment | Partly | The rewrite is produced by a language model (in the demo, a rule-based simulator) and can keep identifying details it did not recognise. |
| Reader of the aggregate output | Partly | Theme summaries and recommendations are written by a language model that read every comment (in the demo, a simulator replays or composes them). They carry no formal privacy guarantee. The redacted source comments stay visible in the app's review screen. |
| Reader of a published per-theme count | Differentially private, when DP is switched on | The counts carry calibrated noise under a stated privacy budget (see `anonymizer/dp.py`). The guarantee covers that noise mechanism under its assumptions: each comment comes from a different contributor, and the budget is per aggregation run. Each run has its own budget accountant, so repeating a release spends a new budget; track repeated releases yourself. The exact counts shown under *Show source comments per theme* are not noised. |
| Holder of an encrypted pseudonym map, without its password | Only against casual reading | The map is obfuscation-grade, not a hardened vault. Offline password guessing is possible. |

Redaction lowers the risk of identifying people. It does not remove it: a
redacted text can still be personal data under the GDPR. Review outputs before
you share them, and keep the original texts, pseudonym maps and any passwords
apart from the outputs.

This is a demo repository. Its corpus is invented. The pattern detectors run
live on every text; the NER detections of the larger engines are precomputed
for the demo texts and replayed; and the language-model steps are a built-in
simulator, not a real model.
