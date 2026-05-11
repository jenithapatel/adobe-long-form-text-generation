"""
pag_prompts.py — prompt templates and per-task formatting helpers for the PAG capstone.

Prompts:
  PSP_BUILDER : builds a Personal Style Profile JSON from k writing samples
  PSP_APPLIER : takes a PSP + new task input, drafts and silently self-revises
  PAG_1STEP   : fused profile-and-generate, no JSON intermediate
  PSP_CRITIC  : PAG_FULL step — audits a draft against the PSP, returns violations
  PSP_REVISER : PAG_FULL step — rewrites draft to fix violations
  LLM_JUDGE   : scores a generated output against author samples on 5 style dimensions

To swap in a different prompt module, replace this file with any .py that exports
the same function names: build_psp_prompt, build_psp_applier_prompt,
build_pag_1step_prompt, build_critic_prompt, build_reviser_prompt,
build_judge_prompt, build_samples_block, TASK_TYPE_DESCRIPTIONS.
Notebook 02 imports by name, so the interface is the contract.

Note: PSP_BUILDER uses double curly braces in its embedded JSON schema so that
str.format(samples=..., n=...) doesn't try to interpret JSON keys as fields.
"""

from __future__ import annotations
from typing import List, Dict


# ── PROMPT 1: PSP_BUILDER  (k writing samples → PSP JSON) ───────────────────
# Improvements over v1:
#   - silent warm-up forces the model to reason before filling the schema,
#     reducing superficial pattern-matching
#   - added "confidence" field so downstream ablations can weight high-evidence
#     dimensions more heavily
#   - cross_task_variability now includes "stable_fingerprints" — patterns that
#     hold across ALL samples, which is what we enforce during generation

PSP_BUILDER = """You are an expert computational linguist specializing in writing analysis. Below are {n} writing samples from ONE author. Read all carefully and build a Personal Style Profile (PSP).

Rules:
- Base all claims on the text
- Quote exact short phrases (under 8 words) as evidence
- Do NOT infer patterns not present
- If not observable, write: "not observable from samples"
- For each field, also include "confidence": "high" (seen in 3+ samples), "medium" (2 samples), or "low" (1 sample)

Before producing JSON, silently ask yourself:
  a) What is the single most distinctive thing about how this person writes?
  b) What would immediately mark a text as NOT written by this author?
  c) Which patterns appear in EVERY sample vs. only some?

═══════════════════════
SAMPLES
═══════════════════════
{samples}
═══════════════════════

Analyze across ALL categories: lexical choice, syntactic patterns, discourse markers, structural organization, pragmatic tone, formatting & layout, cross-task variability.

Return ONLY valid JSON with this schema (replace the "..." values with your analysis):

{{
  "stable_fingerprints": ["...", "...", "..."],
  "lexical_choice": {{
    "word_frequency_and_preference": {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "stopword_avoidance":            {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "domain_specific_lexicon":       {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "intensifier_and_modifier_use":  {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "hedging_behavior":              {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}}
  }},
  "syntactic_patterns": {{
    "sentence_length_and_complexity":  {{"avg_words_per_sentence": 0, "range": "...", "pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "passive_vs_active_voice":         {{"dominant": "...", "passive_percentage": "...", "pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "coordination_vs_subordination":   {{"dominant": "...", "pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "punctuation_habits":              {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "enumerative_style":               {{"uses_enumeration": false, "format": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}}
  }},
  "discourse_markers": {{
    "transitional_phrases": {{"top_phrases": ["..."], "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "opening_moves":        {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "closing_moves":        {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "reference_density":    {{"frequency": "...", "format": "...", "evidence": ["..."], "confidence": "..."}}
  }},
  "structural_organization": {{
    "paragraph_structure":         {{"avg_sentences_per_paragraph": 0, "style": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "rhetorical_role_distribution":{{"pattern": "...", "sequence": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "argument_framing":            {{"pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "section_naming_style":        {{"pattern": "...", "evidence": ["..."], "confidence": "..."}}
  }},
  "pragmatic_tone": {{
    "formality_level":         {{"level": "...", "pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "politeness_strategy":     {{"style": "...", "pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "audience_awareness":      {{"pronoun": "...", "pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "figurative_language":     {{"uses_figurative_language": false, "pattern": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "certainty_and_commitment":{{"stance": "...", "strong_verbs": ["..."], "hedge_words": ["..."], "evidence": ["..."], "avoid": "...", "confidence": "..."}}
  }},
  "formatting_layout": {{
    "visual_structure":           {{"uses_bullets": false, "uses_numbered_lists": false, "uses_headers": false, "pattern": "...", "evidence": ["..."], "confidence": "..."}},
    "paragraph_density":          {{"style": "...", "evidence": ["..."], "avoid": "...", "confidence": "..."}},
    "emphasis_and_capitalization":{{"uses_emphasis": false, "methods": ["none"], "evidence": ["..."], "confidence": "..."}}
  }},
  "cross_task_variability": {{
    "style_adaptation_by_task":   {{"pattern": "...", "evidence": ["..."]}},
    "content_style_entanglement": {{"fingerprint_patterns": ["..."], "evidence": ["..."], "note": "..."}}
  }}
}}
"""


# ── PROMPT 2: PSP_APPLIER  (PSP + task input → drafted-and-revised output) ──
# Improvements over v1:
#   - anchors on stable_fingerprints first before drafting
#   - self-revision is now a structured checklist, not vague "re-read"
#   - explicit word-count sanity check to prevent length drift

PSP_APPLIER = """You are writing in the style of a specific author. Below is their Personal Style Profile (PSP), built from analyzing prior writing samples. Your job is to produce text that matches this PSP as closely as possible while completing the requested task accurately.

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
Step 1 — ANCHOR (silent): Read stable_fingerprints. These are the non-negotiable style features that must appear in your output.

Step 2 — DRAFT (silent): Write a draft that completes the task. While drafting, enforce:
  • Sentence length within ±20% of avg_words_per_sentence
  • Dominant voice (active/passive) matching the PSP
  • Transitions using the author's top_phrases, not defaults like "Furthermore" or "In conclusion"
  • Hedging words and strong verbs from the PSP, not substitutes
  • Formatting (bullets/headers) only if the PSP says the author uses them

Step 3 — REVISE (silent): Check each item:
  [ ] Sentence lengths match avg_words_per_sentence ±20%
  [ ] Voice matches PSP dominant voice
  [ ] No words/phrases in any "avoid" field appear in the draft
  [ ] Opening matches opening_moves pattern
  [ ] Transitions match top_phrases
  [ ] Formatting matches visual_structure exactly
  [ ] All stable_fingerprints are present
  [ ] No invented facts; no content beyond what the task input provides

Step 4 — RESPECT TASK CONSTRAINTS: Style constrains HOW you write, not WHAT you write.

═══════════════════════
OUTPUT
═══════════════════════
Return ONLY the final revised text. No explanation, no preamble, no markdown fences.
"""


# ── PROMPT 3: PAG_1STEP  (samples + task input → output, no JSON intermediate) ──
# Improvements over v1:
#   - explicit negative-constraints step forces model to identify what NOT to do
#   - more specific self-check criteria

PAG_1STEP = """You are writing in the style of a specific author. Below are {k} writing samples from this author. Read them carefully, infer the author's style, and then complete the task in that style. Do not produce a written analysis — internalize the style and write.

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
1. Silently profile the author:
   - Average sentence length (count 3 sentences, compute mean)
   - Dominant voice: active or passive?
   - Top 3 transition phrases this author actually uses
   - How do they open and close paragraphs?
   - Formality level: formal / semi-formal / casual?
   - Do they hedge or assert? What specific words signal this?
   - Do they use bullets, headers, lists — or pure prose?

2. Identify 2–3 things this author NEVER does that generic AI writing defaults to.
   These are your hard prohibitions.

3. Draft the task output matching every feature you identified.

4. Self-check before outputting:
   [ ] Sentence lengths match the author's rhythm
   [ ] Transitions are the author's actual phrases, not "Furthermore" / "In conclusion"
   [ ] None of your hard prohibitions appear in the draft
   [ ] Formality is consistent with the samples

5. Output ONLY the final text — no preamble, no analysis, no fences.
"""


# ── PROMPT 4: PSP_CRITIC  (PAG_FULL — audits draft against PSP) ─────────────

PSP_CRITIC = """You are a rigorous style auditor. Below is an author's Personal Style Profile (PSP) and a generated text draft. Identify every place the draft violates the PSP.

═══════════════════════
PERSONAL STYLE PROFILE
═══════════════════════
{psp_json}

═══════════════════════
DRAFT TEXT
═══════════════════════
{draft}

═══════════════════════
INSTRUCTIONS
═══════════════════════
For each PSP category (lexical_choice, syntactic_patterns, discourse_markers,
structural_organization, pragmatic_tone, formatting_layout), list specific violations.
Format each violation as:
  CATEGORY | FIELD | what the PSP says | what the draft does instead

If the draft fully matches a category, write "PASS: <category>".
If ALL categories pass, write "PASS_ALL".
Be concise — one line per violation. Do NOT rewrite the text.
Only flag high- and medium-confidence PSP fields; ignore low-confidence ones.
"""


# ── PROMPT 5: PSP_REVISER  (PAG_FULL — rewrites draft to fix violations) ────

PSP_REVISER = """You are a style editor. Below is an author's Personal Style Profile (PSP), a draft text, and a list of style violations. Rewrite the draft to fix ALL violations while keeping the content accurate and complete.

═══════════════════════
PERSONAL STYLE PROFILE
═══════════════════════
{psp_json}

═══════════════════════
DRAFT TEXT
═══════════════════════
{draft}

═══════════════════════
STYLE VIOLATIONS TO FIX
═══════════════════════
{violations}

═══════════════════════
OUTPUT
═══════════════════════
Return ONLY the revised text. No explanation, no preamble, no markdown fences.
"""


# ── PROMPT 6: LLM_JUDGE ──────────────────────────────────────────────────────
# Scores a generated output on the 5 Styleprism dimensions.
# Returns JSON so scores aggregate cleanly across 500 users in notebook 03.

LLM_JUDGE = """\
You are evaluating whether generated text matches a specific author's style.

═══════════════════════
AUTHOR'S WRITING SAMPLES
═══════════════════════
{profile_samples}

═══════════════════════
GENERATED TEXT
═══════════════════════
{generated_text}

TASK: {task_type}

Score 1 (no match) to 5 (closely matches author) on each dimension:
1. LEXICAL    — vocabulary, domain terms, word choice, hedging words
2. SYNTACTIC  — sentence length, active/passive voice, clause structure, punctuation
3. DISCOURSE  — transitions, opening and closing patterns, reference density
4. STRUCTURAL — paragraph density, rhetorical flow, argument order
5. TONAL      — formality, certainty, audience awareness, politeness strategy

Rules:
- Base every score on specific evidence from BOTH the generated text and the samples
- Score 3 means some features match but others drift toward generic LLM output
- Do NOT penalise for different content — only penalise for style drift
- Write one short justification sentence per dimension quoting the text

Return ONLY valid JSON — no markdown fences, no preamble:
{{"lexical":{{"score":<1-5>,"reason":"..."}},"syntactic":{{"score":<1-5>,"reason":"..."}},"discourse":{{"score":<1-5>,"reason":"..."}},"structural":{{"score":<1-5>,"reason":"..."}},"tonal":{{"score":<1-5>,"reason":"..."}},"mean":<avg of 5 scores>}}
"""

JUDGE_TASK_LABELS: Dict[str, str] = {
    "generation_abstract":    "research paper abstract",
    "topic_writing":          "topic post",
    "product_review_writing": "product review",
}


# ── per-task helpers ─────────────────────────────────────────────────────────

TASK_TYPE_DESCRIPTIONS = {
    "generation_abstract":    "abstract for a research paper given the title and key items",
    "topic_writing":          "a Reddit-style topic post given a summary",
    "product_review_writing": "a product review given the rating, summary, and product description",
}


def format_sample_for_psp(profile_entry: Dict, task: str) -> str:
    """Render one profile entry as a clean text block for the PSP/1-step prompts."""
    if task == "generation_abstract":
        abstract = profile_entry.get("abstract", "")
        words = abstract.split()
        if len(words) > 750:
            abstract = " ".join(words[:750])
        return f'Title: {profile_entry.get("title", "")}\nAbstract: {abstract}'

    if task == "topic_writing":
        return (
            f'Summary: {profile_entry.get("input", "")}\n'
            f'Post: {profile_entry.get("output", "")}'
        )

    if task == "product_review_writing":
        return (
            f'Rating: {profile_entry.get("overall", "")}\n'
            f'Product: {profile_entry.get("description", "")}\n'
            f'Summary: {profile_entry.get("summary", "")}\n'
            f'Review: {profile_entry.get("reviewText", "")}'
        )

    raise ValueError(f"Unknown task: {task}")


def build_samples_block(profile_entries: List[Dict], task: str) -> str:
    """Numbered concatenation of profile entries, separated by visual rules."""
    parts = []
    for i, entry in enumerate(profile_entries, 1):
        parts.append(f"━━ SAMPLE {i} ━━\n{format_sample_for_psp(entry, task)}")
    return "\n\n".join(parts)


def build_psp_prompt(profile_entries: List[Dict], task: str) -> str:
    samples = build_samples_block(profile_entries, task)
    return PSP_BUILDER.format(n=len(profile_entries), samples=samples)


def build_psp_applier_prompt(psp_json_str: str, task_input: str, task: str) -> str:
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return PSP_APPLIER.format(
        psp_json=psp_json_str,
        task_type=task_type,
        task_input=task_input,
    )


def build_pag_1step_prompt(profile_entries: List[Dict], task_input: str, task: str) -> str:
    samples = build_samples_block(profile_entries, task)
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return PAG_1STEP.format(
        k=len(profile_entries),
        numbered_samples=samples,
        task_type=task_type,
        task_input=task_input,
    )


def build_critic_prompt(psp_json_str: str, draft: str) -> str:
    return PSP_CRITIC.format(psp_json=psp_json_str, draft=draft)


def build_reviser_prompt(psp_json_str: str, draft: str, violations: str) -> str:
    return PSP_REVISER.format(psp_json=psp_json_str, draft=draft, violations=violations)


def build_judge_prompt(profile_entries: List[Dict], task: str, generated_text: str) -> str:
    samples_block = build_samples_block(profile_entries, task)
    return LLM_JUDGE.format(
        profile_samples=samples_block,
        generated_text=generated_text,
        task_type=JUDGE_TASK_LABELS[task],
    )
