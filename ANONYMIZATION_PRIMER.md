# Anonymization of Qualitative Feedback — A Primer

> A self-contained reference covering the theory, the terminology, and how this tool implements it.

---

## 1. Why Anonymize?

Student feedback contains **directly identifying** information ("I'm the only exchange student") and **indirectly identifying** combinations ("female, part-time, over 40, chemistry track"). Publishing raw comments risks re-identification — linking a comment back to a specific person even when names are removed.

Anonymization breaks or weakens that link while preserving the informational value of the feedback.

---

## 2. Two Kinds of Identifying Information

| Type | Definition | Example in feedback |
|---|---|---|
| **Direct identifier (DI)** | Uniquely names a person | `"I'm Sara from the Thornwick cohort"` |
| **Quasi-identifier (QI)** | Indirectly identifies when combined | nationality + programme + year |
| **Sensitive attribute** | The information we want to protect | the complaint itself |

```mermaid
flowchart LR
    A[Raw comment] --> B{Contains DI?}
    B -- yes --> C["Replace with placeholder<br/>e.g. [NAME]"]
    B -- no --> D{Contains QI combination?}
    D -- yes --> E[Generalise or suppress]
    D -- no --> F[Pass through]
    C --> G[Anonymized comment]
    E --> G
    F --> G
```

---

## 3. Privacy Models

### 3.1 k-Anonymity

Every released record must be **indistinguishable from at least k−1 others** on all quasi-identifiers.

> **k = 3** means any comment shares its QI profile with at least 2 others — an attacker cannot pin a comment to fewer than 3 people.

```mermaid
flowchart TD
    subgraph "k=1 (unsafe)"
        P1[Female · BA History · 2024] --> C1[comment A]
    end
    subgraph "k=3 (safe)"
        P2[Female · BA History · 2024] --> C2[comment A]
        P3[Female · BA History · 2024] --> C3[comment B]
        P4[Female · BA History · 2024] --> C4[comment C]
    end
```

**Weakness:** all k records could share the same sensitive value (e.g. all complain about the same lecturer) — an attacker learns the complaint even without knowing who said it.

---

### 3.2 l-Diversity

Extends k-anonymity: within each equivalence class, the sensitive attribute must have **at least l well-represented distinct values**.

> **l = 2** means a group of comments cannot all be about the same topic — there must be genuine diversity.

```mermaid
flowchart LR
    subgraph "k=3 but l=1 (fails)"
        G1["3× {Female·BA History·2024}"] --> S1[All: 'bad grading']
    end
    subgraph "k=3 and l=3 (passes)"
        G2["3× {Female·BA History·2024}"] --> S2a["'bad grading'"]
        G2 --> S2b["'great lectures'"]
        G2 --> S2c["'unclear rubric'"]
    end
```

---

### 3.3 t-Closeness

Even l-diversity can leak distributional information. t-Closeness requires that the **distribution of sensitive values within each group** is no more than **t** away from the overall dataset distribution. This tool measures the distance with the Earth Mover's Distance (EMD) over its ordered risk tiers.

**Why l-diversity is not enough — a concrete example:**

Three students share the QI profile *(exchange student, MSc Chemistry, 2024)*. Globally, comments are 60% neutral/positive and 40% negative. This group technically satisfies l = 2 (both sentiments are present), but their distribution is 5% positive and 95% negative. An attacker knowing this group exists learns that *exchange MSc Chemistry 2024 students were almost universally critical* — the sensitive content is exposed.

```mermaid
flowchart LR
    subgraph Global["Global distribution (reference)"]
        G["60% neutral/positive<br/>40% negative"]
    end
    subgraph GA["Group A — FAILS t-closeness"]
        A1["Comment 1: 'Grading completely opaque'<br/>Comment 2: 'Left every session confused'<br/>Comment 3: 'No feedback on presentations'<br/>→ 5% positive · 95% negative<br/>far from the global distribution  ❌"]
    end
    subgraph GB["Group B — PASSES t-closeness"]
        B1["Comment 4: 'Lectures were clear'<br/>Comment 5: 'Rubric missing but content good'<br/>Comment 6: 'Mixed experience overall'<br/>→ 58% positive · 42% negative<br/>close to the global distribution  ✅"]
    end
    Global --> GA
    Global --> GB
    style GA fill:#7f1d1d,color:#fff
    style GB fill:#14532d,color:#fff
```

Group A violates t-closeness because its risk distribution diverges sharply from the global one — an attacker can infer something sensitive about that specific QI profile even without knowing any individual's identity.

**How t is measured:** the Privacy Metrics page uses the Earth Mover's Distance between each group's risk-tier distribution and the global one. EMD = 0 means identical to global; higher means more skewed (the maximum over this tool's ordered tiers is 0.75). The page's default target is **t ≤ 0.2**; lower t = stricter. Like the other page metrics, it is a heuristic diagnostic, not a formal guarantee.

---

### 3.4 Differential Privacy (DP)

A mathematical guarantee on **aggregate statistics**, not individual records.

> Releasing a count (e.g. "5 comments mentioned poor feedback") satisfies ε-DP if adding or removing one person's comment changes the output by at most a controlled, probabilistic amount — regardless of what else the attacker knows.

Achieved by adding calibrated **random noise** before publishing.

```mermaid
flowchart LR
    T["True count: 5"] --> N["Add noise<br/>Laplace(0, 1/ε)"]
    N --> R["Published count: 4 or 6 or 7"]
    style N fill:#7c3aed,color:#fff
```

#### Effect of ε — concrete example

The LLM found **5 comments** in the theme "Assessment & Grading". Here is what gets published under different ε values using the Laplace mechanism:

| ε | Noise scale (1/ε) | Likely published range | Typical deviation | Verdict |
|---|---|---|---|---|
| 0.1 | 10.0 | −5 to 25 | ±10 | Useless — count could be negative or 5× the truth |
| 0.5 | 2.0 | 1 to 11 | ±2 | Noisy but roughly right |
| **1.0** | **1.0** | **3 to 8** | **±1** | **Good default for feedback reports** |
| 5.0 | 0.2 | 4 to 6 | ±0.2 | Nearly exact — minimal protection |
| 10.0 | 0.1 | ≈5 | ±0.1 | Negligible noise |

#### Laplace vs Gaussian — concrete contrast

Both centred at zero, ε = 1, true count = 5:

| Scenario | Laplace | Gaussian (δ = 1e-5) |
|---|---|---|
| Typical published value | 4, 5, 6 | 4, 5, 6 |
| Occasional outlier | 1, 9 | 2, 8 |
| Rare but possible | −3, **18** | 3, 7 |
| Extreme outlier | −15, **30** | essentially never |

Laplace has **heavy tails** — rarely but meaningfully produces large outliers. Gaussian has **light tails** but requires accepting a small failure probability δ. For a single course-feedback report, Laplace is recommended: the hard guarantee is easier to defend to a review board.

**Two mechanisms:**

| | Laplace | Gaussian |
|---|---|---|
| Guarantee | Pure ε-DP | (ε, δ)-DP |
| Tail behaviour | Heavy — rare large outliers | Light — no extremes |
| Failure probability | Zero | δ (e.g. 1 in 100,000) |
| Best for | Single reports, small cohort | Repeated queries, large datasets |

#### What this tool actually implements

The theory above is generic; the tool's implementation (via IBM's
diffprivlib) is deliberately more specific:

- **Integer theme counts use the discrete Geometric mechanism** (pure ε-DP,
  the integer analogue of Laplace), not float Laplace noise plus rounding.
- **ε is the budget per published count.** A report publishing *k* theme
  counts jointly satisfies (k·ε, k·δ)-DP by sequential composition. Each
  aggregation run has its own budget accountant, which fails closed if that
  run tries to spend more than its budget. The budget is per run: running
  the same release again spends a new budget, and the tool does not add up
  releases across runs, so track repeated releases of the same data yourself.
- **Suppression thresholds apply to the noised count**, so the suppress /
  publish decision cannot leak the true count.
- **Only the counts are differentially private.** The theme summaries,
  subthemes and recommendations are generated by an LLM that read every
  comment and carry no differential-privacy guarantee. Do not describe the
  aggregate output as "differentially private" — only the counts are.
- **The guarantee covers the noise mechanism, under its assumptions** (one
  comment per contributor, the stated ε and δ, the counts released once). It
  says nothing about the redacted source comments, which stay visible in the
  review screen, or about exact counts shown elsewhere in the app.

---

### 3.5 Re-identification Risk

A composite score (0–1) estimating the probability that a specific comment can be linked back to its author, combining:

- Uniqueness of QI combinations
- Presence of rare attributes ("I was the only…")
- First-person self-disclosures (background, employment, demographics)
- Optionally: LLM assessment of the full context

**Risk bands used in this tool:**

| Score | Label | Action |
|---|---|---|
| 0.0 – 0.3 | 🟢 Low | No pattern of concern found; still read it before sharing |
| 0.3 – 0.6 | 🟡 Medium | Consider paraphrasing |
| 0.6 – 1.0 | 🔴 High | Flag for manual review or suppress |

**Are these bands objective?**

Honestly: **not in a formal mathematical sense.** The thresholds (0.3, 0.6) are heuristic conventions aligned with similar tools (ARX, µ-Argus) and the privacy literature. The scores are derived from additive pattern weights — a uniqueness claim ("I was the only") contributes +0.30, a personal background mention +0.20, etc. — clamped to 1.0.

What the scores **can** tell you reliably:

- A **0.85** is genuinely high-risk: multiple strong uniqueness patterns fired
- **Relative rankings** are meaningful: a 0.80 comment is riskier than a 0.40 one
- A **0.0** is trustworthy: no patterns matched and (if LLM scoring is on) the LLM also found nothing

What the scores **cannot** tell you:

- A 0.65 is not "65% probability of re-identification" — there is no formal calibration
- The 0.6 threshold has no mathematical derivation; it is a judgment call
- Scores do not account for what auxiliary data a specific attacker actually holds

Treat the bands as a **triage tool**, not a formal guarantee. Use 🔴 as a trigger for mandatory human review, not as proof of re-identifiability.

---

## 4. Anonymization Techniques

### 4.1 Redaction (Named Entity Recognition)

Detect and replace personal information with type-labelled placeholders.

| Original | Redacted |
|---|---|
| `"I'm Sara from Thornwick"` | `"I'm [NAME] from [LOCATION]"` |
| `"email me at j.smith@example.edu"` | `"email me at [EMAIL]"` |
| `"+44 7700 900123"` | `"[PHONE]"` |

Entities detected: names, locations, organisations, dates, phone numbers, emails, student IDs, URLs.

---

### 4.2 Paraphrasing

Rewrite comments to remove stylometric fingerprints (writing style, unusual vocabulary, sentence structure) while preserving meaning.

```mermaid
flowchart LR
    A["Original:<br/>'The prof literally never<br/>gave us rubrics — shocking'"]
    B["Paraphrased:<br/>'Assessment criteria were<br/>not provided to students'"]
    A -->|LLM rewrite| B
```

Reduces the risk of **authorship attribution** attacks.

---

### 4.3 Aggregation (Thematic Summarisation)

The strongest of the text techniques: individual comments are not part of the published output. Instead, an LLM groups them by theme and produces **summary paragraphs**.

```mermaid
flowchart TD
    C1[comment 1] --> AGG[LLM Aggregator]
    C2[comment 2] --> AGG
    C3[comment 3] --> AGG
    C4[comment 4] --> AGG
    C5[comment 5] --> AGG
    AGG --> T1["Theme: Assessment & Grading<br/>Summary: Several students noted…<br/>Subthemes: Lack of rubrics · Exam mismatch<br/>Recommendations: Publish rubrics in advance"]
    AGG --> T2["Theme: Teaching Quality<br/>Summary: Feedback on delivery was positive…"]
    style AGG fill:#7c3aed,color:#fff
```

Authorship becomes **much harder to recover** — the output describes patterns, not persons. The summaries are written by a model that read every comment, so they can still repeat a distinctive detail: read them before you share them.

---

## 5. The Anonymization Pipeline

```mermaid
flowchart TD
    INPUT["Raw comments<br/>(one per line, plain text)"]
    INPUT --> LEVEL{Anonymization<br/>level}

    LEVEL -->|Redact| R["NER detection<br/>Replace DIs with placeholders"]
    LEVEL -->|Paraphrase| P["Redact first<br/>then LLM rewrite"]
    LEVEL -->|Aggregate| A["Filter blanks & images<br/>Strip source tags<br/>LLM → JSON themes"]

    R --> DP_CHECK{DP enabled?}
    P --> DP_CHECK
    A --> DP_CHECK

    DP_CHECK -->|yes| NOISE["ε-DP noise on published counts<br/>(Geometric mechanism)<br/>Suppress small NOISED groups"]
    DP_CHECK -->|no| OUT

    NOISE --> OUT["Output +<br/>Provenance (PROV-O)<br/>RoPA record<br/>Privacy metrics"]
```

---

## 6. Source Tags

Comments in this tool carry a provenance tag at the end:

```
"The lectures were well structured." [[Source::Discussion Forum]]
```

| Source | Meaning |
|---|---|
| Discussion Forum | Posts on the course's online discussion board |
| Suggestion Box | Anonymous written notes |
| Peer Review Round 2031 | Comments written during a peer-review exercise |
| Help Desk Log | Tickets raised with the student help desk |

The tag is **stripped before the LLM sees it** (so it cannot influence thematic clustering) and shown in the UI in colour-coded italics next to the comment text.

---

## 7. Tool Features

### Core Pipeline
| Feature | Detail |
|---|---|
| **Four protection levels** | Redact · Flag · Paraphrase · Aggregate |
| **NER-based redaction** | spaCy + rule-based detectors for 10+ entity types |
| **LLM paraphrasing** | Rewrites preserving meaning, removes style fingerprints |
| **LLM aggregation** | 5–9 themes, each with subthemes and recommendations |
| **Source tag stripping** | Tags hidden from LLM, shown in UI |
| **Blank/image filtering** | `[IMAGE]`, `n/a`, `—` lines removed before aggregation |

### Privacy Enhancements
| Feature | Detail |
|---|---|
| **Differential privacy** | ε-DP noise (Geometric mechanism) on published theme counts; summaries are not DP |
| **k-anonymity suppression** | Groups below `min_group_size` replaced with suppression notice |
| **Subtheme source indices** | Each subtheme traces back to specific (redacted) comments |
| **Re-identification risk score** | Per-comment 0–1 risk estimate |

### LLM Backends
| Backend | Privacy | Requires |
|---|---|---|
| **Claude** (Anthropic) | Data leaves machine | API key |
| **Ollama** (local) | Fully local, no data egress | Ollama running locally |

### Output & Provenance
| Feature | Detail |
|---|---|
| **PROV-O export** | W3C PROV-O provenance record (`.prov.json`, JSON-LD) |
| **RoPA record** | Draft GDPR Article 30 Record of Processing Activities (`.ropa.json`) |
| **Download buttons** | All outputs downloadable without resetting the app |

### Visualizations
| Tab | What it shows |
|---|---|
| **k-Anonymity** | Equivalence class size distribution |
| **l-Diversity** | Sensitive value spread per group |
| **t-Closeness** | Per-group distance from global distribution |
| **Differential Privacy** | Noise curves, ε/δ sliders, count simulator |
| **Re-ID Risk** | Per-comment risk heatmap |
| **QI Heatmap** | Quasi-identifier co-occurrence matrix |
| **Privacy-Utility Tradeoff** | Radar chart across protection levels |

### Comparison View
Side-by-side diff of original vs. anonymized text with character-level change highlighting, risk score column, and change-rate summary.

---

## 8. Choosing the Right Level

> **Note:** Differential Privacy is only available at the **Aggregate** level in this tool. It adds noise to published theme counts — it cannot be applied to individual redacted or paraphrased comments. And it covers **only the counts**: the theme summaries themselves are LLM-generated text with no DP guarantee.

```mermaid
flowchart TD
    Q1{"Publish individual comments?"}
    Q1 -- No --> Q_DP{"Small cohort or<br/>sensitive content?"}
    Q1 -- Yes --> Q2{"Writing style<br/>a concern?"}

    Q2 -- No --> RED["Redact<br/>Replace DIs with placeholders<br/>⚠️ Style fingerprint remains"]
    Q2 -- Yes --> PAR["Paraphrase<br/>Redact + LLM rewrite<br/>Style fingerprint removed"]

    Q_DP -- Yes --> AGG_DP["Aggregate + DP<br/>Themes only · Counts noised<br/>per-count ε (Geometric)<br/>✅ Strongest protection here"]
    Q_DP -- No --> AGG["Aggregate<br/>Themes only · Exact counts<br/>Authorship much harder to recover"]

    RED --> REVIEW["Human review<br/>of flagged comments"]
    PAR --> REVIEW
    REVIEW --> OUT["Publish"]
    AGG --> OUT
    AGG_DP --> OUT

    style AGG_DP fill:#1d4ed8,color:#fff
    style AGG fill:#1e40af,color:#fff
    style RED fill:#78350f,color:#fff
    style PAR fill:#4a044e,color:#fff
```

**Reading the flowchart:**

| You need… | Choose |
|---|---|
| Individual comments, no style concern, internal use | **Redact** |
| Individual comments, style is a concern, or external sharing | **Paraphrase** |
| No individual comments, cohort > 20, internal | **Aggregate** |
| No individual comments, small cohort, external or regulated | **Aggregate + DP** |

---

## 9. Robustness Against External Data

The techniques above operate on the comments in isolation. A real attacker rarely does.

### 9.1 The Mosaic Effect

Individual pieces of information that seem harmless in isolation become identifying when combined with external data. This is well-documented — the two canonical examples:

- **AOL (2006):** Search logs were released with user IDs replaced by numbers. Within days, reporters identified at least one searcher by name, purely from the content of the searches.
- **Netflix Prize (2008):** Narayanan & Shmatikov showed that "anonymized" movie ratings could be re-identified by cross-referencing with public IMDb reviews — even when ratings were perturbed.

In the context of course feedback: a comment reading *"as the only part-time student in my cohort who also works at [ORG]"* is re-identifiable even after `[ORG]` is redacted, if the programme director knows only one part-time student had that job.

```mermaid
flowchart LR
    A["Redacted comment<br/>'I'm the only exchange student<br/>from [LOCATION]'"]
    B["External data<br/>Enrollment records:<br/>1 exchange student<br/>from Portugal, MSc 2024"]
    C["Re-identified:<br/>João Silva, MSc Chemistry 2024"]
    A -- "combined with" --> B --> C
    style C fill:#dc2626,color:#fff
```

---

### 9.2 How Each Technique Holds Up

#### Redaction — **weak against background knowledge**

Redaction removes *known* direct identifiers but cannot anticipate every combination of quasi-identifiers an attacker might exploit. If an adversary has access to:

- Enrollment records (programme, year, nationality, part-time status)
- LinkedIn profiles or institutional directories
- Prior writing samples from the same person

…they can often re-identify even clean-looking redacted comments. Redaction should be considered a **first layer**, not a complete solution.

#### Paraphrasing — **moderate, degrades with writing samples**

Paraphrasing removes stylistic fingerprints from *this* text. But if an attacker has another text from the same author (an essay, a LinkedIn post, a previous survey), they can train a stylometric classifier and compare. The more writing samples available externally, the weaker the protection.

The protection improves when paraphrasing is thorough enough to produce genuinely neutral, generic language — at the cost of losing some nuance.

#### k-Anonymity / l-Diversity / t-Closeness — **fundamentally limited**

These models define quasi-identifiers *in advance*. The critical assumption is that you know which attributes are sensitive. External data can reveal new quasi-identifiers you did not anticipate:

> You suppress nationality + programme + year. But if the attacker also has the course evaluation timestamps (publicly visible in an LMS), they can add time-of-submission as a fourth quasi-identifier, collapsing your k=5 groups to k=1.

This is known as the **open-world assumption problem** — privacy models designed under a closed-world assumption (we know all the data) fail when the world turns out to be open.

#### Aggregation — **strong, with one caveat**

Because individual comments are not published, external data has no published record to link back to a person. (The summaries can still repeat a distinctive detail, so read them before sharing.) The attacker can at best infer *"person X probably contributed to theme Y"* if they know what X said.

This **membership inference** is a real but limited attack: it tells the attacker which theme X cares about, not the content of their specific comment.

#### Differential Privacy — **provably robust against arbitrary background knowledge**

This is DP's most important theoretical property. The formal definition explicitly allows the adversary to have **any prior knowledge** about the other participants. The guarantee still holds because DP bounds the *influence* of any single individual on the output distribution — regardless of what else the attacker knows.

> DP does not prevent an attacker from learning about the group. It prevents them from learning whether any specific individual was in it.

```mermaid
flowchart TD
    A["Attacker has:<br/>- Enrollment records<br/>- LinkedIn profiles<br/>- Writing samples<br/>- Any auxiliary data"]
    B["DP output:<br/>noisy count = 6"]
    C["What attacker learns:<br/>possibly 5–8 comments<br/>in this theme"]
    D["What attacker CANNOT learn:<br/>whether person X specifically<br/>contributed"]
    A --> B --> C
    B --> D
    style D fill:#16a34a,color:#fff
```

---

### 9.3 Summary Table — Robustness Against External Data

| Technique | Background knowledge attack | Linkage attack | Membership inference | Stylometric attack |
|---|---|---|---|---|
| **Redaction** | Weak | Weak | N/A | Weak |
| **Paraphrasing** | Weak–moderate | Weak | N/A | Moderate |
| **k / l / t models** | Weak (open-world) | Weak–moderate | N/A | N/A |
| **Aggregation** | Strong | Strong | Limited | Strong |
| **Differential Privacy** | **Provably robust** | **Provably robust** | Moderate | N/A |

---

### 9.4 Practical Defence Layers

No single technique is sufficient. The strongest real-world posture combines them:

```mermaid
flowchart TD
    RAW["Raw comments"]
    RAW --> L1["Layer 1: Redact DIs<br/>(NER)"]
    L1 --> L2["Layer 2: Paraphrase<br/>(remove style fingerprints)"]
    L2 --> L3["Layer 3: Aggregate<br/>(publish themes, not comments)"]
    L3 --> L4["Layer 4: DP noise<br/>on published counts"]
    L4 --> L5["Layer 5: Access control<br/>(who sees even the anonymized output?)"]
    style L4 fill:#7c3aed,color:#fff
    style L3 fill:#1d4ed8,color:#fff
```

Access control (Layer 5) is outside the scope of this tool but critical — an anonymized report shared with 200 people including the original respondents provides much weaker protection than one shared only with programme directors.

---

## 10. Long-term Durability

### 10.1 Quantum Computing

Quantum computers threaten cryptographic security through two algorithms:
- **Shor's algorithm** — breaks RSA and elliptic-curve cryptography (factoring, discrete log)
- **Grover's algorithm** — quadratic speedup on unstructured search (O(N) → O(√N))

The anonymization techniques in this tool do **not** rely on cryptographic hardness, so the threat profile is different from, say, encrypted databases.

| Technique | Quantum threat | Reason |
|---|---|---|
| **Differential Privacy** | None | Mathematical/probabilistic guarantee, no hardness assumption |
| **Aggregation** | None | No individual comment in the output (summaries still need reading) |
| **Paraphrasing** | Low–medium | Quantum-enhanced ML could improve authorship attribution |
| **Redaction** | Medium | Grover speedup on identity-search; quantum ML improves inference |
| **k / l / t models** | Medium–high | Linkage attacks cheaper; computational model of privacy |

**DP + Aggregation** is the most quantum-durable combination because both provide guarantees that are independent of computational power.

---

### 10.2 Advances in AI / LLMs

Even without quantum, sufficiently powerful future AI models pose a re-identification risk to redaction and paraphrasing:

- **Better NER in reverse:** future models may infer redacted entities from surrounding context
- **Zero-shot stylometric attribution:** large models trained on internet-scale text may match writing style without explicit training samples
- **Semantic fingerprinting:** even paraphrased text may carry semantic patterns unique to an individual if the paraphrase is too faithful

Aggregation and DP remain robust because they do not depend on linguistic unpredictability — they operate at the structural level, not the text level.

---

### 10.3 The One Durable Principle

Across all future threat vectors, one property consistently holds:

> **Data that is never published is much harder to re-identify.**

Aggregation keeps individual records out of the published output (the redacted comments still appear in the app's review screen). DP bounds what the noised counts can reveal, under the mechanism's assumptions. Everything else — redaction, paraphrasing, k-anonymity — is defence-in-depth on top of these two foundations, not a substitute for them.

---

---

## 11. Glossary

| Term | Definition |
|---|---|
| **ε (epsilon)** | DP privacy budget — lower is more private |
| **δ (delta)** | DP failure probability (Gaussian only) |
| **k-anonymity** | Every QI combination shared by ≥ k records |
| **l-diversity** | ≥ l distinct sensitive values per equivalence class |
| **t-closeness** | Sensitive value distribution ≤ t from global distribution |
| **Quasi-identifier (QI)** | Attribute that, combined, can re-identify |
| **Direct identifier (DI)** | Attribute that alone identifies (name, email) |
| **Sensitivity** | Maximum change one person can cause in a statistic |
| **Laplace mechanism** | Adds Laplace(0, Δf/ε) noise — pure ε-DP |
| **Geometric mechanism** | Discrete analogue of Laplace for integer counts — pure ε-DP (what this tool uses) |
| **Gaussian mechanism** | Adds N(0,σ²) noise — (ε,δ)-DP |
| **PROV-O** | W3C provenance ontology for audit trails |
| **RoPA** | GDPR Article 30 Record of Processing Activities |
| **NER** | Named Entity Recognition — ML model that detects entity types in text |
| **Source tag** | `[[Source::Name]]` provenance marker stripped before LLM processing |
| **Subtheme** | Fine-grained cluster within a theme, with its own source comments |
| **Suppression** | Replacing a group with a privacy notice when count < min_group_size |
