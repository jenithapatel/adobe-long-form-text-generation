# PAG Experiment Prompts

**Project:** Personalized Text Generation via Fine-Grained Style Decomposition  
**Sponsor:** Adobe Research | ADS Capstone I  
**Team:** Amulya Rayasam, Anisa Dye, Jenitha Patel, Sameeksha Kini

This document contains all prompts used across the PAG experiment methods evaluated on the [LongLaMP benchmark](https://huggingface.co/datasets/LongLaMP/LongLaMP) (Abstract Generation, Review Writing, Topic Writing).

---

## Experiment Overview

| Method | Prompts Used | API Calls per Sample |
|---|---|---|
| No Profile | — (no LLM prompt for profile; task instruction only) | 1 |
| Randomize Profiles | — (task instruction + wrong user's profile entries) | 1 |
| LongLaMP (contriever) | — (task instruction + retrieved profile entries) | 1 |
| PAG (1-step; contriever) | Prompt 3 | 1 |
| PAG (contriever) | Prompt 1 → Prompt 2 | 2 |
| PAG (1-step + judge-regenerate; contriever) | Prompt 3 → Prompt 4 | 2 |

---

## Baselines (No Custom Prompt)

The non-personalized and LongLaMP RAG baselines use simple task instruction templates with no custom prompt engineering. The task instruction varies by task type:

**Abstract Generation (LongLaMP-2)**
```
You are a scientific writing assistant.
Given the paper title and keywords below, write a complete abstract.

{task_input}

Abstract:
```

**Review Writing (LongLaMP-3)**
```
You are a product reviewer.
Given the product description, rating, and experience summary below, write a detailed review.

{task_input}

Review:
```

**Topic Writing (LongLaMP-4)**
```
You are writing a Reddit post.
Given the post summary below, write the full post content.

{task_input}

Post:
```

For the **LongLaMP (contriever)** baseline, the top-k=5 retrieved profile entries are prepended to the task instruction:

```
Below are examples of this user's previous writing:

[Profile entry 1]
{retrieved_sample_1}

[Profile entry 2]
{retrieved_sample_2}

...

---

{task_instruction}
```

For **Randomize Profiles**, the same template is used but profile entries are drawn from a randomly selected different user.

---

## Prompt 1 — PSP Builder

**Used in:** PAG (contriever) — Step 1 of 2  
**Purpose:** Analyzes k=5 retrieved profile entries from a user's writing history and produces a structured JSON Personal Style Profile (PSP) capturing their authorship fingerprint across 7 stylistic dimensions.  
**Input:** k writing samples from the user's profile  
**Output:** JSON PSP object

```
You are an expert computational linguist specializing in writing analysis. Below are {n} writing samples from ONE author. Read all carefully and build a Personal Style Profile (PSP).

Rules:
- Base all claims on the text
- Quote exact phrases as evidence
- Do NOT infer patterns not present
- If not observable, write: "not observable from samples"

═══════════════════════
SAMPLES
═══════════════════════
{samples}
═══════════════════════

Analyze across ALL categories: lexical choice, syntactic patterns, discourse markers, structural organization, pragmatic tone, formatting & layout, cross-task variability.

Return ONLY valid JSON with this schema (replace the "..." values with your analysis):

{
  "lexical_choice": {
    "word_frequency_and_preference": {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "stopword_avoidance":            {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "domain_specific_lexicon":       {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "intensifier_and_modifier_use":  {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "hedging_behavior":              {"pattern": "...", "evidence": ["..."], "avoid": "..."}
  },
  "syntactic_patterns": {
    "sentence_length_and_complexity":  {"avg_words_per_sentence": 0, "pattern": "...", "evidence": ["..."], "avoid": "..."},
    "passive_vs_active_voice":         {"dominant": "...", "passive_percentage": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."},
    "coordination_vs_subordination":   {"dominant": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."},
    "punctuation_habits":              {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "enumerative_style":               {"uses_enumeration": false, "format": "...", "evidence": ["..."], "avoid": "..."}
  },
  "discourse_markers": {
    "transitional_phrases": {"top_phrases": ["..."], "evidence": ["..."], "avoid": "..."},
    "opening_moves":        {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "closing_moves":        {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "reference_density":    {"frequency": "...", "format": "...", "evidence": ["..."]}
  },
  "structural_organization": {
    "paragraph_structure":          {"avg_sentences_per_paragraph": 0, "style": "...", "evidence": ["..."], "avoid": "..."},
    "rhetorical_role_distribution": {"pattern": "...", "sequence": "...", "evidence": ["..."], "avoid": "..."},
    "argument_framing":             {"pattern": "...", "evidence": ["..."], "avoid": "..."},
    "section_naming_style":         {"pattern": "...", "evidence": ["..."]}
  },
  "pragmatic_tone": {
    "formality_level":          {"level": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."},
    "politeness_strategy":      {"style": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."},
    "audience_awareness":       {"pronoun": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."},
    "figurative_language":      {"uses_figurative_language": false, "pattern": "...", "evidence": ["..."], "avoid": "..."},
    "certainty_and_commitment": {"stance": "...", "strong_verbs": ["..."], "hedge_words": ["..."], "evidence": ["..."], "avoid": "..."}
  },
  "formatting_layout": {
    "visual_structure":            {"uses_bullets": false, "uses_numbered_lists": false, "uses_headers": false, "pattern": "...", "evidence": ["..."]},
    "paragraph_density":           {"style": "...", "evidence": ["..."], "avoid": "..."},
    "emphasis_and_capitalization": {"uses_emphasis": false, "methods": ["none"], "evidence": ["..."]}
  },
  "cross_task_variability": {
    "style_adaptation_by_task":   {"pattern": "...", "evidence": ["..."]},
    "content_style_entanglement": {"fingerprint_patterns": ["..."], "evidence": ["..."], "note": "..."}
  }
}
```

### PSP StylePrism Dimensions

The PSP captures 7 stylistic axes defined by the StylePrism framework:

| Dimension | What It Captures |
|---|---|
| Lexical Choice | Recurring words, preferred synonyms, domain vocabulary, hedging, intensifiers |
| Syntactic Patterns | Sentence length/complexity, active/passive voice ratio, punctuation habits |
| Discourse Markers | Transitional phrases, opening and closing moves, reference density |
| Structural Organization | Paragraph length, rhetorical role distribution, argument framing |
| Pragmatic Tone | Formality level, politeness strategy, audience awareness, certainty vs. hedging |
| Formatting & Layout | Bullets, headers, lists vs. plain prose, visual emphasis |
| Cross-Task Variability | How style shifts across task types; fingerprint patterns |

---

## Prompt 2 — PSP Applier

**Used in:** PAG (contriever) — Step 2 of 2  
**Purpose:** Takes the JSON PSP produced by Prompt 1 and generates a task output that replicates the user's style. Includes a silent self-revision step where the model checks its draft against the PSP before finalizing.  
**Input:** PSP JSON (from Prompt 1) + task input  
**Output:** Stylistically conditioned task completion

```
You are writing in the style of a specific author. Below is their Personal Style Profile (PSP), built from analyzing prior writing samples. Your job is to produce text that matches this PSP as closely as possible while completing the requested task accurately.

═══════════════════════
PERSONAL STYLE PROFILE
═══════════════════════
{psp_json}

═══════════════════════
TASK
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

═══════════════════════
INSTRUCTIONS
═══════════════════════
Step 1 — DRAFT (silent): Write a draft that completes the task. While drafting, actively conform to every applicable PSP field — sentence length, voice, hedging, transitional phrases, paragraph density, formatting choices. Use the "evidence" phrases as stylistic anchors but do NOT copy them verbatim if they would be content-irrelevant to this task.

Step 2 — REVISE (silent): Re-read your draft against the PSP. For each PSP category, ask: does the draft match the stated pattern? If a PSP field says "avoid X," confirm X is absent. If avg_words_per_sentence is N, check your draft is within ±20% of N. If passive_percentage is "low," count passives. Rewrite anywhere the draft drifts.

Step 3 — RESPECT TASK CONSTRAINTS: The output must still be a faithful completion of the task input. Style is a constraint on HOW you write, not WHAT you write. Do not invent facts. Do not add bullets/headers unless the PSP indicates the author uses them.

═══════════════════════
OUTPUT
═══════════════════════
Return ONLY the final revised text. No explanation, no preamble, no markdown fences, no "Here is the abstract:" — just the text itself.
```

---

## Prompt 3 — PAG 1-Step

**Used in:** PAG (1-step; contriever) and PAG (1-step + judge-regenerate; contriever) — Step 1  
**Purpose:** Fused single-call version of PAG. The model infers the user's style implicitly from retrieved samples and generates the output in one pass, including a silent self-check. No explicit JSON PSP is produced.  
**Input:** k=5 retrieved writing samples + task input  
**Output:** Stylistically conditioned task completion

```
You are writing in the style of a specific author. Below are {k} writing samples from this author. Read them carefully, infer the author's style, and then complete the task in that style. Do not produce a written analysis — internalize the style and write.

═══════════════════════
AUTHOR'S WRITING SAMPLES
═══════════════════════
{numbered_samples}

═══════════════════════
TASK
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

═══════════════════════
INSTRUCTIONS
═══════════════════════
1. Silently identify the author's recurring style features: sentence rhythm, word choices, hedging, transitions, paragraph structure, tone, formatting.
2. Draft the task output matching those features.
3. Briefly self-check that your draft matches the style of the samples; revise if it drifts.
4. Output ONLY the final text — no preamble, no analysis, no fences.
```

---

## Prompt 4 — PAG Judge-Regenerate

**Used in:** PAG (1-step + judge-regenerate; contriever) — Step 2 of 2  
**Purpose:** Takes the initial output from Prompt 3, scores it against a 9-criterion rubric using the ground truth as a scoring reference only, and regenerates an improved version based on the rubric diagnosis. The ground truth is explicitly hidden from the regeneration step to prevent data leakage.  
**Input:** Initial generated output (from Prompt 3) + k=5 retrieved writing samples + ground truth (scoring reference only) + task input  
**Output:** Rubric scores JSON + improved regenerated text

```
You are an expert writing evaluator and ghostwriter. Your task has two steps:
STEP 1 — evaluate a generated text using the ground truth as a scoring reference only.
STEP 2 — produce an improved version WITHOUT referencing the ground truth.

═══════════════════════
AUTHOR'S WRITING SAMPLES
(used to assess and replicate stylistic fidelity)
═══════════════════════
{numbered_samples}

═══════════════════════
TASK INPUT
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

═══════════════════════
GENERATED OUTPUT TO EVALUATE
═══════════════════════
{generated_output}

═══════════════════════
STEP 1 — EVALUATE
(the ground truth below is for scoring reference ONLY — do not copy it)
═══════════════════════
Ground truth output (scoring reference only):
{ground_truth}

Score the generated output on each criterion below using a 1–5 scale.

Scoring scale:
  1 = Poor  |  2 = Below average  |  3 = Adequate  |  4 = Good  |  5 = Excellent

DIMENSION A — STYLISTIC FIDELITY (compare generated output to the author's writing samples):
  A1. Lexical Match         — vocabulary, preferred words, domain-specific terms
  A2. Syntactic Match       — sentence length, complexity, active/passive voice ratio
  A3. Tone & Formality      — formality level, hedging behavior, certainty stance
  A4. Discourse & Structure — transitions, opening/closing moves, paragraph density
  A5. Formatting            — bullets, headers, lists vs. plain prose

DIMENSION B — TASK QUALITY (use ground truth only to assess coverage and length):
  B1. Content Coverage      — key information present relative to ground truth
  B2. Factual Consistency   — no hallucination or contradiction of the task input
  B3. Fluency & Coherence   — readability, internal consistency, prose quality
  B4. Length Appropriateness — output length relative to ground truth

Return your evaluation in this exact JSON format:
```json
{
  "scores": {
    "A1_lexical_match": 0,
    "A2_syntactic_match": 0,
    "A3_tone_formality": 0,
    "A4_discourse_structure": 0,
    "A5_formatting": 0,
    "B1_content_coverage": 0,
    "B2_factual_consistency": 0,
    "B3_fluency_coherence": 0,
    "B4_length_appropriateness": 0
  },
  "style_fidelity_score": 0.0,
  "task_quality_score": 0.0,
  "overall_score": 0.0,
  "weakest_criteria": ["...", "..."],
  "specific_issues": "..."
}
```

═══════════════════════
STEP 2 — REGENERATE
(work only from the task input and author samples — do NOT copy from the ground truth)
═══════════════════════
Using only the rubric scores and specific issues identified above, produce an improved version.
Your only references for regeneration are: the task input, the author's writing samples, and your diagnosis.

Improvement priorities (in order):
1. Fix any criterion scored 1 or 2 first — these are critical failures.
2. Then improve criteria scored 3 — bring them to 4 or 5.
3. Do not change anything already scoring 4 or 5.
4. Style corrections (Dimension A) must not alter factual content.
5. Content corrections (Dimension B) must not introduce new facts not in the task input.

The improved output must:
- Complete the same task as the original using only the task input as content source
- Match the author's style as reflected in their writing samples
- Be comparable in length to the ground truth
- Contain no preamble, explanation, or meta-commentary
- NOT reproduce phrases or sentences from the ground truth

═══════════════════════
OUTPUT FORMAT
═══════════════════════
Return your response in exactly this structure:

EVALUATION:
```json
<your scores JSON from Step 1>
```

REGENERATED OUTPUT:
<improved text only, no quotes, no fences>
```

### Rubric: Style Fidelity & Task Quality Scoring

#### Dimension A — Stylistic Fidelity (scored against user's writing samples)

| Criterion | 1 — Poor | 3 — Adequate | 5 — Excellent |
|---|---|---|---|
| A1. Lexical Match | Generic vocabulary, no overlap with author's word choices | Some shared vocabulary but inconsistent | Closely mirrors author's word preferences and domain lexicon |
| A2. Syntactic Match | Clearly different rhythm — too long/short, opposite voice | Roughly similar length but structure drifts | Sentence rhythm, length, and voice match the samples closely |
| A3. Tone & Formality | Completely different register, opposite hedging | Generally similar but occasional tone mismatches | Tone, formality, and hedging are indistinguishable from the author |
| A4. Discourse & Structure | Different structural logic, different paragraph density | Some structural similarities but transitions differ | Structural organization mirrors the author's rhetorical patterns |
| A5. Formatting | Opposite formatting style (e.g., heavy bullets when author uses prose) | Mostly matching with minor deviations | Formatting choices are consistent with the author's samples |

**Style Fidelity Score = mean(A1, A2, A3, A4, A5) → range 1.0–5.0**

#### Dimension B — Task Quality (scored against ground truth)

| Criterion | 1 — Poor | 3 — Adequate | 5 — Excellent |
|---|---|---|---|
| B1. Content Coverage | Misses most key content | Covers main points but omits details | Covers content comprehensively, comparable to ground truth |
| B2. Factual Consistency | Contains invented or contradicted facts | Mostly consistent with minor errors | Fully consistent with the task input, no hallucination |
| B3. Fluency & Coherence | Incoherent, hard to follow | Readable but some awkward transitions | Fluent, coherent, publication-quality prose |
| B4. Length Appropriateness | Severely over or under (>50% deviation) | Within 25–50% of ground truth length | Within 25% of ground truth length |

**Task Quality Score = mean(B1, B2, B3, B4) → range 1.0–5.0**

#### Combined Score

**Overall Score = 0.5 × Style Fidelity + 0.5 × Task Quality → range 1.0–5.0**

> **Note on ground truth usage:** The ground truth is passed to the judge for scoring Dimensions A and B but is explicitly withheld from the regeneration step via prompt instruction. This prevents the model from copying ground truth text into the regenerated output, which would inflate ROUGE/METEOR scores artificially.

---

## Profile Entry Formatting

Each task formats profile entries differently before inserting them into prompts:

**Abstract Generation (LongLaMP-2)**
```
Title: {title}
Abstract: {abstract_text truncated to 750 words}
```

**Review Writing (LongLaMP-3)**
```
Rating: {overall}/5
Product: {description}
Summary: {summary}
Review: {reviewText}
```

**Topic Writing (LongLaMP-4)**
```
Summary: {input}
Post: {output}
```

Multiple entries are separated by visual rules and numbered:
```
━━ SAMPLE 1 ━━
{entry_1}

━━ SAMPLE 2 ━━
{entry_2}

...
```

---

## Implementation Notes

- All prompts are implemented in `pag_experiments/pag_prompts.py`
- Prompt routing and message building is handled by `pag_experiments/prompt_builder.py`
- Experiment orchestration (retrieval, generation, caching, evaluation) is in `pag_experiments/run_experiments.py`
- PSPs are cached per user to `outputs/LongLaMP{X}/psp_cache_LongLaMP-{X}.json` to avoid redundant API calls on re-runs
- Judge rubric scores are cached per user to `outputs/LongLaMP{X}/judge_cache_LongLaMP-{X}.json` for downstream stylometric analysis
- Profile entries are sanitized for content filter compliance before being sent to the API (`data_utils.sanitize_records`)
- All experiments use `k=5` retrieved profile entries via Contriever dense retrieval, with recency-ordered fallback
