"""
pag_prompts.py
==============
All prompt templates and supporting functions for the PAG (Personalized
Agentic Generation) pipeline.

This file contains:
  1.  PSP_PROMPT              — extracts a Personal Style Profile from a user's past writings (PAG Step 1)
  2.  format_profile_samples  — formats raw LongLaMP profile entries into a readable block for the PSP prompt
  3.  psp_to_instructions     — converts the PSP JSON into a plain-English style constraint block (used in generation)
  4.  build_pag_prompt        — generation prompt: style instructions + task (PAG Step 2, used by pag_1step)
  5.  _compact_profile_block  — formats 3 real profile samples compactly, used to ground revision in actual writing
  6.  build_critique_prompt   — revision prompt for pag_multistep: critiques the draft against PSP + real samples
  7.  build_judge_revise_prompt — revision prompt for pag_judge_revise: critiques using real samples only (no PSP)
  8.  JUDGE_PROMPT            — evaluation prompt: scores a generated text on 5 StylePrism dimensions (LLM-as-judge)
  9.  judge_one               — runs a single LLM-as-judge call and parses the returned scores JSON

How these fit together in the pipeline:
  pag_1step:        PSP_PROMPT → psp_to_instructions → build_pag_prompt
  pag_multistep:    PSP_PROMPT → psp_to_instructions → build_pag_prompt → build_critique_prompt (revises with PSP + real samples)
  pag_judge_revise: PSP_PROMPT → psp_to_instructions → build_pag_prompt → build_judge_revise_prompt (revises with real samples only)
  LLM-as-judge:     JUDGE_PROMPT / judge_one  (run after generation, not during)
"""

from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# 1. PSP_PROMPT  —  PAG Step 1: extract Personal Style Profile
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   Given k writing samples from one author, asks the LLM to analyze them
#   across all 7 StylePrism dimensions and return a structured JSON object
#   called the Personal Style Profile (PSP). This is called ONCE per user
#   and cached to disk. Every downstream generation step reads the cached PSP.
#
# Why one prompt for all 7 dimensions:
#   Stylistic dimensions interact — passive voice and hedging often co-occur,
#   formal tone correlates with specific lexical choices, etc

PSP_PROMPT = """\
You are an expert computational linguist specializing in authorship analysis. \
Below are {n} writing samples from ONE author. Read all carefully and build a \
Personal Style Profile (PSP) following the StylePrism framework.

Rules:
- Base ALL claims on the text — do NOT infer patterns not present
- Quote exact phrases as evidence
- If a dimension is not observable, write: "not observable from samples"

═══════════════════════════════════════════════════════
AUTHOR'S WRITING SAMPLES
═══════════════════════════════════════════════════════
{samples}
═══════════════════════════════════════════════════════

Analyze across ALL 7 StylePrism categories:

━━━ 1. LEXICAL CHOICE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1.1 Word Frequency & Preference
    Detects recurring words, preferred synonyms, idiosyncratic vocabulary.
    Example: uses "vitally important" instead of "very important"
1.2 Stopword Avoidance / Usage
    Whether author avoids starting with "The", "This", "It", etc.
    Example: starts abstracts with content words not function words
1.3 Domain-Specific Lexicon
    Technical or field-specific vocabulary tendencies.
    Example: "serves as", "gives rise to", "provides a foundation for"
1.4 Intensifier & Modifier Use
    Degree of assertiveness or emphasis.
    Example: frequent "extremely", "remarkably", "fundamentally"
1.5 Hedging Behavior
    Cautious vs. assertive phrasing patterns.
    Example: "may", "might", "could" vs. "is", "demonstrates"

━━━ 2. SYNTACTIC PATTERNS ━━━━━━━━━━━━━━━━━━━━━━━━━━
2.1 Sentence Length & Complexity
    Average sentence length, clause depth, punctuation frequency.
    Example: long multi-clause vs. short direct sentences
2.2 Passive vs. Active Voice
    Ratio of passive to active constructions.
    Example: "We propose" vs. "is proposed"
2.3 Coordination vs. Subordination
    Preference for connecting or nesting ideas.
    Example: "because", "although" vs. "and", "then"
2.4 Punctuation Habits
    Frequency of commas, parentheses, semicolons, etc.
    Example: avoids dashes, prefers commas
2.5 Enumerative Style
    Frequency of lists or structured enumerations.
    Example: "(1)... (2)..." common in academic writing

━━━ 3. DISCOURSE MARKERS ━━━━━━━━━━━━━━━━━━━━━━━━━━━
3.1 Transitional Phrases
    Recurrent connective or bridging expressions.
    Example: "As a first step toward", "The key challenge is that"
3.2 Opening Moves
    Typical ways of beginning paragraphs or the abstract itself.
    Example: "We propose...", "This paper...", or direct noun start
3.3 Closing Moves
    How arguments or sections conclude.
    Example: "This provides a foundation...", "Overall, we demonstrate..."
3.4 Reference Density
    Frequency of citations or attributions.
    Example: uses "(Smith et al., 2023)" often

━━━ 4. STRUCTURAL ORGANIZATION ━━━━━━━━━━━━━━━━━━━━━
4.1 Paragraph Structure
    Average paragraph length and internal cohesion.
    Example: short dense vs. long narrative paragraphs
4.2 Rhetorical Role Distribution
    Frequency of problem, contribution, and implication statements.
    Example: "The goal is to...", "We make the following contributions..."
4.3 Argument Framing
    Logical order and transition structure.
    Example: "The key challenge is that... We address this by..."
4.4 Section Naming Style
    Naming consistency and section organization.
    Example: prefers "Motivation" over "Introduction"

━━━ 5. PRAGMATIC TONE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
5.1 Formality Level
    Degree of formality or conversational tone.
    Example: formal academic vs. casual explanatory
5.2 Politeness Strategy
    Softening vs. direct tone and mitigation strategies.
    Example: "I appreciate your input" vs. "This is incorrect."
5.3 Audience Awareness
    Inclusive or direct reference to reader.
    Example: "We" vs. "you"
5.4 Figurative Language
    Use of analogy, metaphor, or idiom.
    Example: "gives rise to a new wave of methods"
5.5 Certainty & Commitment
    Confidence conveyed via modal verbs or stance.
    Example: "clearly shows" vs. "suggests"

━━━ 6. FORMATTING & LAYOUT ━━━━━━━━━━━━━━━━━━━━━━━━━
6.1 Visual Structure
    Use of bullets, numbering, or headings.
    Example: lists in emails or papers
6.2 Paragraph Density
    Consistency of idea segmentation.
    Example: one idea per paragraph vs. merged ideas
6.3 Emphasis & Capitalization
    Use of visual emphasis in text.
    Example: "IMPORTANT", bold phrases, italics

━━━ 7. CROSS-TASK VARIABILITY ━━━━━━━━━━━━━━━━━━━━━
7.1 Style Adaptation by Task
    How writing style changes across task types.
    Example: polite in emails vs. formal in papers
7.2 Content-Style Entanglement
    Consistency of stylistic cues across content topics.
    Example: "Key challenge" phrase appears across papers and reviews

OUTPUT: Return ONLY valid JSON. No preamble. No markdown fences.

{{
  "lexical_choice": {{
    "word_frequency_and_preference":  {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "stopword_avoidance":             {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "domain_specific_lexicon":        {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "intensifier_and_modifier_use":   {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "hedging_behavior":               {{"pattern": "...", "evidence": ["..."], "avoid": "..."}}
  }},
  "syntactic_patterns": {{
    "sentence_length_and_complexity": {{"avg_words_per_sentence": 0, "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "passive_vs_active_voice":        {{"dominant": "...", "passive_pct": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "coordination_vs_subordination":  {{"dominant": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "punctuation_habits":             {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "enumerative_style":              {{"uses_enumeration": false, "format": "...", "evidence": ["..."]}}
  }},
  "discourse_markers": {{
    "transitional_phrases":           {{"top_phrases": ["...", "..."], "evidence": ["..."], "avoid": "..."}},
    "opening_moves":                  {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "closing_moves":                  {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "reference_density":              {{"frequency": "...", "format": "...", "evidence": ["..."]}}
  }},
  "structural_organization": {{
    "paragraph_structure":            {{"avg_sentences": 0, "style": "...", "evidence": ["..."], "avoid": "..."}},
    "rhetorical_role_distribution":   {{"sequence": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "argument_framing":               {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "section_naming_style":           {{"pattern": "...", "evidence": ["..."]}}
  }},
  "pragmatic_tone": {{
    "formality_level":                {{"level": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "politeness_strategy":            {{"style": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "audience_awareness":             {{"pronoun": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "figurative_language":            {{"uses": false, "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "certainty_and_commitment":       {{"stance": "...", "strong_verbs": ["..."], "hedge_words": ["..."], "evidence": ["..."], "avoid": "..."}}
  }},
  "formatting_layout": {{
    "visual_structure":               {{"uses_bullets": false, "uses_numbered_lists": false, "pattern": "...", "evidence": ["..."]}},
    "paragraph_density":              {{"style": "...", "evidence": ["..."], "avoid": "..."}},
    "emphasis_and_capitalization":    {{"uses_emphasis": false, "methods": ["none"], "evidence": ["..."]}}
  }},
  "cross_task_variability": {{
    "style_adaptation_by_task":       {{"pattern": "...", "evidence": ["..."]}},
    "content_style_entanglement":     {{"fingerprint_patterns": ["...", "..."], "evidence": ["..."], "note": "..."}}
  }}
}}"""


# ══════════════════════════════════════════════════════════════════════════════
# 2. format_profile_samples  —  format raw LongLaMP entries for PSP prompt
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   Converts the list of raw profile dicts from LongLaMP into a numbered,
#   human-readable block that slots into {samples} in PSP_PROMPT.
#   Each task type has different keys in its profile dicts, so this function
#   handles the three tasks separately.
#
# max_words truncates long texts to avoid hitting the model's context limit.
# The PSP call already uses large inputs — keeping samples to ~300 words each
# keeps the total prompt under the safe range for gpt-4.1-mini.
#
def _trunc(text: str, max_words: int = 400) -> str:
    """Truncate text to max_words words, appending '[...]' if cut."""
    words = str(text).split()
    return " ".join(words[:max_words]) + (" [...]" if len(words) > max_words else "")


def format_profile_samples(
    profile: list[dict],
    subset: str,
    max_words: int = 300,
) -> str:
    """
    Format up to len(profile) entries as a numbered block for PSP_PROMPT.

    Args:
        profile  : list of profile item dicts from LongLaMP
        subset   : LongLaMP subset name, e.g. "abstract_generation_user"
        max_words: truncate each writing sample to this many words

    Returns:
        Multi-line string with [Sample 1], [Sample 2], ... blocks.
    """
    blocks = []
    for i, p in enumerate(profile, 1):
        if "abstract_generation" in subset:
            abstract = _trunc(p.get("abstract", ""), max_words)
            blocks.append(
                f"[Sample {i}]\n"
                f"Title: {p.get('title', '')}\n"
                f"Abstract: {abstract}"
            )
        elif "product_review" in subset:
            review = _trunc(p.get("reviewText", ""), max_words)
            blocks.append(
                f"[Sample {i}]\n"
                f"Product: {_trunc(p.get('description', ''), 40)}\n"
                f"Rating: {p.get('overall', '')}/5\n"
                f"Summary: {p.get('summary', '')}\n"
                f"Review: {review}"
            )
        elif "topic_writing" in subset:
            post = _trunc(p.get("output", ""), max_words)
            blocks.append(
                f"[Sample {i}]\n"
                f"Topic: {p.get('input', '')}\n"
                f"Post: {post}"
            )
    return "\n\n".join(blocks)


# ══════════════════════════════════════════════════════════════════════════════
# 3. psp_to_instructions  —  convert PSP JSON → plain-English style constraints
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   The PSP JSON is rich and deeply nested. This function flattens it into a
#   readable bullet-point block that gets prepended to the generation prompt.
#   The generation model reads these bullets as explicit style constraints to
#   follow when writing.
#
# Design decisions:
#   - Only non-empty, non-placeholder ("...") fields are included. If PSP
#     extraction found nothing for a dimension, that dimension is omitted
#     rather than including a useless bullet.
#   - Evidence quotes from the PSP are shown inline so the model has a concrete
#     example of the author's phrasing for each pattern.
#   - Fingerprint patterns (from cross_task_variability) are shown with a ★
#     and explicitly labelled "must appear in every output" — these are the
#     author's most consistent stylistic signatures.
#
def psp_to_instructions(psp: dict) -> str:
    """
    Convert a PSP dict into a plain-English style instruction block.

    Args:
        psp: dict returned by extract_psp() or loaded from cache

    Returns:
        Multi-line string of style constraints for the generation prompt.
        Falls back to a generic instruction if psp has a parse_error.
    """
    if psp.get("parse_error"):
        return "Write in a clear, professional style appropriate for the task."

    def _v(d: dict, k: str) -> str:
        """Return field value, or '' if missing/placeholder/None."""
        val = d.get(k, "")
        return "" if val in ("...", "not observable from samples", None, "") else str(val)

    lines = ["PERSONAL STYLE PROFILE — follow every constraint:\n"]

    # ── Lexical Choice ────────────────────────────────────────────────────────
    lc = psp.get("lexical_choice", {})
    lines.append("VOCABULARY:")
    for key, label in [
        ("word_frequency_and_preference", "Recurring words/phrases"),
        ("stopword_avoidance",            "Sentence starts"),
        ("domain_specific_lexicon",       "Technical phrases to use"),
        ("intensifier_and_modifier_use",  "Intensifiers"),
        ("hedging_behavior",              "Hedging style"),
    ]:
        item = lc.get(key, {})
        p    = _v(item, "pattern")
        a    = _v(item, "avoid")
        ev   = [e for e in item.get("evidence", []) if e != "..."]
        if p:
            lines.append(f"  • {label}: {p}" + (f' (e.g., "{ev[0]}")' if ev else ""))
        if a:
            lines.append(f"    ✗ Avoid: {a}")

    # ── Syntactic Patterns ────────────────────────────────────────────────────
    sp = psp.get("syntactic_patterns", {})
    lines.append("\nSENTENCE STRUCTURE:")
    sl  = sp.get("sentence_length_and_complexity", {})
    avg = sl.get("avg_words_per_sentence", 0)
    if avg and avg != "...":
        lines.append(f"  • Avg sentence length: ~{avg} words. {_v(sl, 'pattern')}")
    for key, label in [
        ("passive_vs_active_voice",       "Voice"),
        ("coordination_vs_subordination", "Clause connection"),
        ("punctuation_habits",            "Punctuation"),
    ]:
        p = _v(sp.get(key, {}), "pattern")
        if p:
            lines.append(f"  • {label}: {p}")
    enum = sp.get("enumerative_style", {})
    if enum.get("uses_enumeration") and _v(enum, "format"):
        lines.append(f"  • Enumeration: {enum['format']} format.")

    # ── Discourse Markers ─────────────────────────────────────────────────────
    dm = psp.get("discourse_markers", {})
    lines.append("\nDISCOURSE:")
    phrases = [p for p in dm.get("transitional_phrases", {}).get("top_phrases", [])
               if p != "..."]
    if phrases:
        lines.append(f"  • Transitions: {', '.join(phrases[:5])}")
    p = _v(dm.get("opening_moves", {}), "pattern")
    if p:
        lines.append(f"  • Opening style: {p}")
    p = _v(dm.get("closing_moves", {}), "pattern")
    if p:
        lines.append(f"  • Closing style: {p}")

    # ── Structural Organization ───────────────────────────────────────────────
    so = psp.get("structural_organization", {})
    lines.append("\nSTRUCTURE:")
    para  = so.get("paragraph_structure", {})
    avg_s = para.get("avg_sentences", 0)
    if avg_s and avg_s != "...":
        lines.append(f"  • ~{avg_s} sentences per paragraph, {_v(para, 'style')} style.")
    p = _v(so.get("rhetorical_role_distribution", {}), "sequence")
    if p:
        lines.append(f"  • Sequence: {p}")
    p = _v(so.get("argument_framing", {}), "pattern")
    if p:
        lines.append(f"  • Argument logic: {p}")

    # ── Pragmatic Tone ────────────────────────────────────────────────────────
    pt = psp.get("pragmatic_tone", {})
    lines.append("\nTONE:")
    form = pt.get("formality_level", {})
    lv   = _v(form, "level")
    fp   = _v(form, "pattern")
    if lv or fp:
        lines.append(f"  • Formality: {lv}. {fp}")
    pron = _v(pt.get("audience_awareness", {}), "pronoun")
    if pron:
        lines.append(f"  • Use pronoun '{pron}'.")
    cert   = pt.get("certainty_and_commitment", {})
    stance = _v(cert, "stance")
    strong = [x for x in cert.get("strong_verbs", []) if x != "..."]
    hedges = [x for x in cert.get("hedge_words", []) if x != "..."]
    if stance:
        lines.append(f"  • Certainty: {stance}.")
        if strong:
            lines.append(f"    Strong verbs: {', '.join(strong[:4])}")
        if hedges:
            lines.append(f"    Hedge words: {', '.join(hedges[:4])}")

    # ── Formatting & Layout ───────────────────────────────────────────────────
    fl = psp.get("formatting_layout", {})
    lines.append("\nFORMATTING:")
    p = _v(fl.get("visual_structure", {}), "pattern")
    if p:
        lines.append(f"  • Layout: {p}")
    p = _v(fl.get("paragraph_density", {}), "style")
    if p:
        lines.append(f"  • Paragraph density: {p}")

    # ── Cross-task fingerprints ────────────────────────────────────────────────
    ct  = psp.get("cross_task_variability", {})
    fps = [f for f in
           ct.get("content_style_entanglement", {}).get("fingerprint_patterns", [])
           if f != "..."]
    if fps:
        lines.append("\nFINGERPRINT — must appear in every output:")
        for fp_item in fps[:3]:
            lines.append(f"  ★ {fp_item}")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# 4. build_pag_prompt  —  PAG Step 2: style-conditioned generation
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   Combines the style instruction block (from psp_to_instructions) with the
#   actual task input (e.g., the paper title for abstracts) into a single
#   generation prompt. This is the prompt sent to the LLM to produce the
#   personalized output.
#
# Key instruction: "Do NOT copy content from profile samples — adopt their
# STYLE only." This is critical to avoid the model plagiarising the profile
# rather than genuinely generating new content in the author's style.
#
def build_pag_prompt(
    inp: str,
    style_instructions: str,
    subset: str,
) -> str:
    """
    Build the generation prompt for PAG (Step 2).

    Args:
        inp               : the raw task input string from LongLaMP
        style_instructions: output of psp_to_instructions()
        subset            : LongLaMP subset name

    Returns:
        Full prompt string ready to send to the LLM.
    """
    if "abstract_generation" in subset:
        task_note = (
            "Write a complete research paper abstract (150-250 words). "
            "Output ONLY the abstract. No title, no 'Abstract:' label."
        )
    elif "product_review" in subset:
        task_note = "Write a product review (100-200 words). Output ONLY the review."
    elif "topic_writing" in subset:
        task_note = "Write a post or essay (200-400 words). Output ONLY the content."
    else:
        task_note = "Output ONLY the response."

    sep = "=" * 55
    return (
        f"{style_instructions}\n\n"
        f"{sep}\n"
        f"TASK\n"
        f"{sep}\n"
        f"{task_note}\n"
        f"Do NOT copy content from profile samples — adopt their STYLE only.\n\n"
        f"{inp}\n\n"
        f"Response:"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 5. _compact_profile_block  —  helper: format real samples for revision
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   Returns k real profile samples as a short, readable block. This is used
#   in both build_critique_prompt and build_judge_revise_prompt so the
#   revision model can anchor its rewrite in the author's ACTUAL writing,
#   not just our abstracted bullet-point summary of it.
#
# Why this matters:
#   psp_to_instructions() is a lossy conversion — it summarises the PSP into
#   bullets but loses specific phrasing nuance. Showing real samples alongside
#   (or instead of) the PSP gives the model concrete examples to emulate.
#
def _compact_profile_block(
    profile: list[dict],
    subset: str,
    k: int = 3,
    max_words: int = 150,
) -> str:
    """
    Format k real profile samples as a compact block for revision prompts.

    Args:
        profile  : list of profile item dicts
        subset   : LongLaMP subset name
        k        : number of samples to include
        max_words: truncate each sample to this many words

    Returns:
        Multi-line string with [Sample 1], [Sample 2], ... blocks.
    """
    blocks = []
    for i, p in enumerate(profile[:k], 1):
        if "abstract_generation" in subset:
            text = " ".join(p.get("abstract", "").split()[:max_words])
            blocks.append(f"[Sample {i}] Title: {p.get('title', '')}\n{text}")
        elif "product_review" in subset:
            text = " ".join(p.get("reviewText", "").split()[:max_words])
            blocks.append(f"[Sample {i}] {text}")
        elif "topic_writing" in subset:
            text = " ".join(p.get("output", "").split()[:max_words])
            blocks.append(f"[Sample {i}] {text}")
        else:
            blocks.append(f"[Sample {i}] {str(p)[:300]}")
    return "\n\n".join(blocks)


# ══════════════════════════════════════════════════════════════════════════════
# 6. build_critique_prompt  —  pag_multistep: revise using PSP + real samples
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   Used in the pag_multistep pipeline. After the initial generation (from
#   build_pag_prompt), this prompt asks the model to:
#     1. Score the draft on 5 style dimensions (1-5)
#     2. Identify the 2-3 worst violations
#     3. Rewrite to fix them
#
# Key difference from build_judge_revise_prompt:
#   This prompt shows BOTH the PSP instructions AND real profile samples.
#   The PSP provides structured constraints; the real samples provide concrete
#   style anchors in the author's own words. Using both gives the strongest
#   grounding for revision.
#
# Output format:
#   The model returns JSON with keys: scores, violations, revised_text.
#   The pipeline extracts revised_text as the final output.
#
def build_critique_prompt(
    generated: str,
    style_instructions: str,
    profile_block: str,
) -> str:
    """
    Build the self-critique + revision prompt for pag_multistep.

    Args:
        generated         : the initial draft from build_pag_prompt
        style_instructions: output of psp_to_instructions()
        profile_block     : output of _compact_profile_block()

    Returns:
        Prompt string. Expected model response is JSON with
        {scores, violations, revised_text}.
    """
    return (
        f"You generated the text below. Evaluate it against the author's Personal "
        f"Style Profile and their actual writing samples, then produce a revised version.\n\n"
        f"PERSONAL STYLE PROFILE (structured constraints):\n{style_instructions}\n\n"
        f"AUTHOR'S ACTUAL WRITING SAMPLES (use these as style anchors for revision):\n"
        f"{profile_block}\n\n"
        f"GENERATED TEXT:\n{generated}\n\n"
        f"1. Score each dimension 1-5 (1=poor, 5=closely matches author):\n"
        f"   vocabulary / syntactic / discourse / structural / tonal\n"
        f"2. Identify the 2-3 worst style violations — be specific.\n"
        f"3. Rewrite fixing those violations. Keep the same content and meaning.\n\n"
        f"Return ONLY valid JSON:\n"
        '{"scores":{"vocabulary":0,"syntactic":0,"discourse":0,"structural":0,"tonal":0},'
        '"violations":["..."],"revised_text":"full revised text here"}'
    )


# ══════════════════════════════════════════════════════════════════════════════
# 7. build_judge_revise_prompt  —  pag_judge_revise: revise using real samples only
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   Used in the pag_judge_revise pipeline. Same generate-then-revise structure
#   as pag_multistep, but the revision model sees ONLY the author's real
#   writing samples — no PSP instructions, no bullet-point abstraction.
#
# Why this is a separate mode:
#   This tests the hypothesis that grounding revision directly in real writing
#   (skipping the PSP intermediate) produces better style alignment. If
#   pag_judge_revise JUDGE score > pag_multistep JUDGE score, the PSP
#   flattening step is losing information and we should revisit it. If they're
#   similar, the PSP abstraction is sufficient and the simpler pipeline wins.
#
# Output format: same as build_critique_prompt (scores, violations, revised_text).
#
def build_judge_revise_prompt(
    generated: str,
    profile_block: str,
    subset: str,
) -> str:
    """
    Build the judge-and-revise prompt for pag_judge_revise.

    Args:
        generated    : the initial draft from build_pag_prompt
        profile_block: output of _compact_profile_block()
        subset       : LongLaMP subset name (used for task description)

    Returns:
        Prompt string. Expected model response is JSON with
        {scores, violations, revised_text}.
    """
    if "abstract_generation" in subset:
        task_note = "research paper abstract (150-250 words)"
    elif "product_review" in subset:
        task_note = "product review (100-200 words)"
    elif "topic_writing" in subset:
        task_note = "topic post or essay (200-400 words)"
    else:
        task_note = "written response"

    return (
        f"You are a writing style expert. Below are writing samples from a specific "
        f"author and a draft {task_note} generated to match their style.\n\n"
        f"AUTHOR'S WRITING SAMPLES:\n{profile_block}\n\n"
        f"GENERATED DRAFT:\n{generated}\n\n"
        f"1. Score the draft on each dimension (1=poor, 5=closely matches author):\n"
        f"   - LEXICAL: vocabulary, domain terms, word preferences\n"
        f"   - SYNTACTIC: sentence length, active/passive voice, clause structure\n"
        f"   - DISCOURSE: transitions, how the text opens and closes\n"
        f"   - STRUCTURAL: paragraph density, rhetorical flow, argument order\n"
        f"   - TONAL: formality, certainty level, audience awareness\n"
        f"2. Identify the 2-3 specific ways the draft does NOT sound like this author.\n"
        f"3. Rewrite the draft so it sounds like this author. "
        f"Keep the same topic and factual content — only change HOW it is written.\n\n"
        f"Return ONLY valid JSON:\n"
        '{"scores":{"lexical":0,"syntactic":0,"discourse":0,"structural":0,"tonal":0},'
        '"violations":["..."],"revised_text":"full revised text here"}'
    )


# ══════════════════════════════════════════════════════════════════════════════
# 8. JUDGE_PROMPT  —  LLM-as-judge: score a generated text on 5 dimensions
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   After all generation is complete, this prompt is used to evaluate how well
#   each generated text matches the author's style. It is run as a separate
#   evaluation step (not during generation) and produces a score 1-5 on each
#   of the 5 StylePrism dimensions used in the judge: lexical, syntactic,
#   discourse, structural, tonal.
#
# Why this matters:
#   ROUGE and METEOR measure word overlap with the ground truth. But the
#   ground truth is just ONE possible output — PAG may produce something
#   stylistically perfect but worded differently, giving a low ROUGE score
#   despite being a better personalised output. The LLM-as-judge captures
#   what ROUGE misses: does this text actually sound like the author?
#
# Cost note:
#   max_tokens=80 is sufficient for this prompt (output is a short JSON with
#   5 numbers). This makes judge calls cheap: ~$5-6 for N=500 × 6 modes.
#
JUDGE_PROMPT = """\
You are evaluating whether generated text matches a specific author's style.

AUTHOR'S WRITING SAMPLES:
{profile_samples}

GENERATED TEXT:
{generated_text}

TASK: {task_type}

Score 1 (no match) to 5 (closely matches author) on each dimension:
1. LEXICAL    — vocabulary, domain terms, word choice
2. SYNTACTIC  — sentence length, active/passive voice, clause structure
3. DISCOURSE  — transitions, opening and closing patterns
4. STRUCTURAL — paragraph density, rhetorical flow, argument order
5. TONAL      — formality, certainty, audience awareness

Return ONLY valid JSON:
{{"lexical":<1-5>,"syntactic":<1-5>,"discourse":<1-5>,"structural":<1-5>,"tonal":<1-5>,"mean":<avg>}}"""


# Task-type labels used to fill {task_type} in JUDGE_PROMPT.
JUDGE_TASK_LABELS: dict[str, str] = {
    "abstract_generation_user":     "research paper abstract",
    "abstract_generation_temporal": "research paper abstract",
    "product_review_user":          "product review",
    "product_review_temporal":      "product review",
    "topic_writing_user":           "topic post",
    "topic_writing_temporal":       "topic post",
}


# ══════════════════════════════════════════════════════════════════════════════
# 9. judge_one  —  run a single LLM-as-judge call and parse the scores
# ══════════════════════════════════════════════════════════════════════════════
#
# What it does:
#   Formats JUDGE_PROMPT for one (sample, generated_text) pair, calls the LLM,
#   parses the returned JSON, and recomputes the mean from the 5 dimension
#   scores (in case the model computed it wrong).
#
# Returns None if:
#   - generated_text is empty (nothing to score)
#   - the LLM call fails or returns nothing
#   - the JSON cannot be parsed
#
# The caller (run_judge_parallel in the notebook) handles None gracefully
# by excluding that sample from the average.
#
def judge_one(
    sample: dict,
    generated_text: str,
    subset: str,
    call_llm_fn,            # pass the notebook's call_llm() function
) -> Optional[dict]:
    """
    Run LLM-as-judge for one generated text.

    Args:
        sample         : one LongLaMP sample dict (needs sample["profile"])
        generated_text : the generated text to evaluate
        subset         : LongLaMP subset name
        call_llm_fn    : the call_llm() function from the notebook
                         (passed in to keep this file dependency-free)

    Returns:
        Dict with keys lexical, syntactic, discourse, structural, tonal, mean
        (all floats 1.0-5.0), or None on failure.
    """
    if not generated_text or not generated_text.strip():
        return None

    prompt = JUDGE_PROMPT.format(
        profile_samples=_compact_profile_block(sample["profile"], subset, k=3),
        generated_text=generated_text[:1500],   # truncate to keep prompt short
        task_type=JUDGE_TASK_LABELS.get(subset, "text"),
    )

    raw = call_llm_fn(prompt, temperature=0.0, max_tokens=80)
    if not raw:
        return None

    # Strip markdown fences if model wraps output in ```json ... ```
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```", 2)[-1].rsplit("```", 1)[0].strip()

    try:
        scores = json.loads(cleaned)
        dims   = ["lexical", "syntactic", "discourse", "structural", "tonal"]
        vals   = [float(scores.get(d, 3)) for d in dims]
        scores["mean"] = round(sum(vals) / len(vals), 3)
        return scores
    except Exception:
        return None
