"""
pag_psp_judge.py  --  PSP-augmented LLM-as-judge evaluation.

WHAT THIS DOES (the new idea):
    Standard judge:  (k samples + ground truth) vs generated text  -> scores
    PSP judge:       (PSP_author + k samples) vs (PSP_generated + generated text) -> richer scores

    After generating text, we extract a PSP from THAT generated text (same
    PSP_BUILDER prompt used on the author's samples). The judge then sees both
    PSPs side-by-side and can do a structural comparison:
        "The author's PSP says avg_words_per_sentence=28 and passive_percentage=low.
         The generated text's PSP says avg_words_per_sentence=19 and passive_percentage=high.
         Score A2 (Syntactic Match) as 2."

    This gives the judge richer, more precise signal than comparing raw text
    alone. The PSP makes implicit stylistic differences explicit and quantified.

TWO OUTPUTS:
    1. Scores (same Dim-A / Dim-B rubric as pag_judge_eval.py -- comparable)
    2. Style gap analysis (per-dimension delta between author PSP and generated PSP)
       which can be fed back into a regeneration prompt to fix weak dimensions.

REGENERATION LOOP (optional):
    scores -> identify weak dims (score <= 3) -> build targeted revision prompt
    using (author PSP, generated PSP, style gaps) -> regenerate -> re-judge

USAGE:
    Drop this file into PAG-Capstone-Azure/code/
    Then use the notebook cell at the bottom of this file in notebook 04.
"""

from __future__ import annotations
from typing import Optional


# -- PROMPT 1: Extract PSP from generated text -------------------------------
# Identical to PSP_BUILDER but used on ONE generated text, not k real samples.
# We reuse the same schema so both PSPs are structurally comparable.
# The only change: framing says "one generated text" not "k writing samples".

PSP_FROM_GENERATED = """\
You are an expert computational linguist. You have been given a single generated text.
Extract its stylistic features into a Personal Style Profile (PSP) using the same schema
as you would for a real author's samples.

Rules:
- Base all claims on the text
- Quote exact phrases as evidence
- If not observable, write: "not observable from single text"

=======================
GENERATED TEXT
=======================
{generated_text}
=======================

Extract across ALL categories: lexical choice, syntactic patterns, discourse markers,
structural organization, pragmatic tone, formatting & layout.

Return ONLY valid JSON with this schema:

{{
  "lexical_choice": {{
    "word_frequency_and_preference": {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "stopword_avoidance":            {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "domain_specific_lexicon":       {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "intensifier_and_modifier_use":  {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "hedging_behavior":              {{"pattern": "...", "evidence": ["..."], "avoid": "..."}}
  }},
  "syntactic_patterns": {{
    "sentence_length_and_complexity":  {{"avg_words_per_sentence": 0, "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "passive_vs_active_voice":         {{"dominant": "...", "passive_percentage": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "coordination_vs_subordination":   {{"dominant": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "punctuation_habits":              {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "enumerative_style":               {{"uses_enumeration": false, "format": "...", "evidence": ["..."], "avoid": "..."}}
  }},
  "discourse_markers": {{
    "transitional_phrases": {{"top_phrases": ["..."], "evidence": ["..."], "avoid": "..."}},
    "opening_moves":        {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "closing_moves":        {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "reference_density":    {{"frequency": "...", "format": "...", "evidence": ["..."]}}
  }},
  "structural_organization": {{
    "paragraph_structure":         {{"avg_sentences_per_paragraph": 0, "style": "...", "evidence": ["..."], "avoid": "..."}},
    "rhetorical_role_distribution":{{"pattern": "...", "sequence": "...", "evidence": ["..."], "avoid": "..."}},
    "argument_framing":            {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "section_naming_style":        {{"pattern": "...", "evidence": ["..."]}}
  }},
  "pragmatic_tone": {{
    "formality_level":         {{"level": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "politeness_strategy":     {{"style": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "audience_awareness":      {{"pronoun": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "figurative_language":     {{"uses_figurative_language": false, "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "certainty_and_commitment":{{"stance": "...", "strong_verbs": ["..."], "hedge_words": ["..."], "evidence": ["..."], "avoid": "..."}}
  }},
  "formatting_layout": {{
    "visual_structure":            {{"uses_bullets": false, "uses_numbered_lists": false, "uses_headers": false, "pattern": "...", "evidence": ["..."]}},
    "paragraph_density":           {{"style": "...", "evidence": ["..."], "avoid": "..."}},
    "emphasis_and_capitalization": {{"uses_emphasis": false, "methods": ["none"], "evidence": ["..."]}}
  }}
}}
"""


# -- PROMPT 2: PSP-augmented judge -------------------------------------------
# The key innovation: judge sees BOTH PSPs, not just raw text.

PSP_AUGMENTED_JUDGE_PROMPT = """\
You are an expert writing evaluator. You have been given:
1. The author's Personal Style Profile (PSP) -- extracted from their real writing samples
2. The author's actual writing samples (k samples)
3. A generated text and its PSP -- extracted from the generated output itself
4. The ground truth -- what the author actually wrote for this task

Your job is to score the generated text by comparing it against the author's style
at TWO levels: (a) the structured PSP comparison, and (b) the raw text comparison.

===================================
AUTHOR'S PERSONAL STYLE PROFILE
(extracted from their real writing samples)
===================================
{author_psp_json}

===================================
AUTHOR'S WRITING SAMPLES
(k real samples -- use as style reference)
===================================
{author_samples}

===================================
GENERATED TEXT
===================================
{generated_text}

===================================
GENERATED TEXT'S PSP
(extracted from the generated text above -- compare field-by-field against author PSP)
===================================
{generated_psp_json}

===================================
GROUND TRUTH
(what the author actually wrote -- anchor for Dimension B)
===================================
{ground_truth}

===================================
TASK
===================================
Task type: {task_type}
Task input: {task_input}

===================================
EVALUATION INSTRUCTIONS
===================================
Score using a 1-5 scale:
  1 = Poor  |  2 = Below average  |  3 = Adequate  |  4 = Good  |  5 = Excellent

DIMENSION A -- STYLISTIC FIDELITY
Compare the generated text's PSP against the author's PSP field-by-field.
Look for concrete mismatches: different avg_words_per_sentence, different passive_percentage,
different dominant transitional phrases, different formality level, etc.

  A1. Lexical Match         -- do word_frequency_and_preference, domain_specific_lexicon,
                               hedging_behavior match between the two PSPs?
  A2. Syntactic Match       -- does sentence_length_and_complexity (avg_words_per_sentence),
                               passive_vs_active_voice (dominant, passive_percentage) match?
  A3. Tone & Formality      -- does formality_level, certainty_and_commitment, politeness_strategy match?
  A4. Discourse & Structure -- do transitional_phrases, opening_moves, closing_moves,
                               paragraph_structure match?
  A5. Formatting            -- does visual_structure, paragraph_density, emphasis match?

DIMENSION B -- TASK QUALITY (compare generated text against ground truth)
  B1. Content Coverage      -- key information from ground truth present?
  B2. Factual Consistency   -- no invented facts?
  B3. Fluency & Coherence   -- grammatically correct and logically structured?
  B4. Length Appropriateness -- within ~10% of ground truth length?

Additionally, identify the STYLE GAPS -- specific PSP fields where the two PSPs differ most.
These will be used to guide targeted regeneration.

Return ONLY valid JSON (you may wrap it in a ```json fenced block, or return it raw --
either is fine, just keep it as a single top-level object with the fields below):

```json
{{
  "dimension_a": {{
    "A1_lexical_match": 0,
    "A2_syntactic_match": 0,
    "A3_tone_formality": 0,
    "A4_discourse_structure": 0,
    "A5_formatting": 0,
    "style_fidelity_score": 0.0
  }},
  "dimension_b": {{
    "B1_content_coverage": 0,
    "B2_factual_consistency": 0,
    "B3_fluency_coherence": 0,
    "B4_length_appropriateness": 0,
    "task_quality_score": 0.0
  }},
  "style_gaps": [
    {{
      "psp_field": "syntactic_patterns.sentence_length_and_complexity.avg_words_per_sentence",
      "author_value": "28",
      "generated_value": "19",
      "severity": "high"
    }}
  ],
  "weakest_criteria": ["...", "..."],
  "evaluation_notes": "..."
}}
```
"""


# -- PROMPT 3: Targeted regeneration using style gaps ------------------------

TARGETED_REGENERATION_PROMPT = """\
You are writing in the style of a specific author. A previous generation attempt was made
but the judge identified specific style gaps. Your job is to rewrite the text fixing
ONLY the identified style gaps without changing the content or introducing new issues.

===================================
AUTHOR'S PERSONAL STYLE PROFILE
===================================
{author_psp_json}

===================================
TASK
===================================
Task type: {task_type}
Task input: {task_input}

===================================
PREVIOUS GENERATION (to revise)
===================================
{previous_generation}

===================================
IDENTIFIED STYLE GAPS (fix these specifically)
===================================
{style_gaps_text}

===================================
INSTRUCTIONS
===================================
1. Read the previous generation carefully.
2. For each style gap listed above, fix that specific dimension.
   For example:
   - If avg_words_per_sentence is too low: rewrite sentences to be longer and more complex
   - If passive_percentage is too high: convert passive constructions to active voice
   - If transitional phrases don't match: replace transitions with the author's preferred ones
   - If formality_level is wrong: adjust the register throughout
3. Do NOT change factual content. Do NOT introduce new information.
4. The rewrite should fix style gaps while keeping everything that already matched.

Return ONLY the revised text. No preamble, no explanation, no fences.
"""


# -- Helper functions --------------------------------------------------------

TASK_TYPE_DESCRIPTIONS = {
    "generation_abstract":    "abstract for a research paper given the title and key items",
    "topic_writing":          "a Reddit-style topic post given a summary",
    "product_review_writing": "a product review given the rating, summary, and product description",
}


def build_psp_from_generated_prompt(generated_text: str) -> str:
    """Build prompt to extract PSP from a single generated text."""
    return PSP_FROM_GENERATED.format(generated_text=generated_text)


def build_psp_augmented_judge_prompt(
    author_psp_json: str,
    author_samples: str,
    generated_text: str,
    generated_psp_json: str,
    ground_truth: str,
    task: str,
    task_input: str,
) -> str:
    """Build the PSP-augmented judge prompt."""
    return PSP_AUGMENTED_JUDGE_PROMPT.format(
        author_psp_json=author_psp_json,
        author_samples=author_samples,
        generated_text=generated_text,
        generated_psp_json=generated_psp_json,
        ground_truth=ground_truth,
        task_type=TASK_TYPE_DESCRIPTIONS[task],
        task_input=task_input,
    )


def format_style_gaps_for_prompt(style_gaps: list) -> str:
    """Convert the style_gaps list from judge output into readable text for regeneration."""
    if not style_gaps:
        return "No specific style gaps identified."
    lines = []
    for gap in style_gaps:
        field = gap.get("psp_field", "unknown")
        author_val = gap.get("author_value", "?")
        gen_val = gap.get("generated_value", "?")
        severity = gap.get("severity", "medium")
        lines.append(
            f"- [{severity.upper()}] {field}\n"
            f"    Author's style: {author_val}\n"
            f"    Generated text: {gen_val}\n"
            f"    Fix: rewrite to match author's style"
        )
    return "\n".join(lines)


def build_targeted_regeneration_prompt(
    author_psp_json: str,
    task: str,
    task_input: str,
    previous_generation: str,
    style_gaps: list,
) -> str:
    """Build targeted regeneration prompt from style gaps."""
    style_gaps_text = format_style_gaps_for_prompt(style_gaps)
    return TARGETED_REGENERATION_PROMPT.format(
        author_psp_json=author_psp_json,
        task_type=TASK_TYPE_DESCRIPTIONS[task],
        task_input=task_input,
        previous_generation=previous_generation,
        style_gaps_text=style_gaps_text,
    )


# -- Robust JSON extraction --------------------------------------------------

def _extract_dim_dict(response: str):
    """Return the first JSON object in `response` that contains both
    'dimension_a' and 'dimension_b' as dict-valued keys, or None.

    Tries, in order:
      1. ```json ... ``` fenced blocks (any case for the language tag)
      2. ``` ... ``` fenced blocks (no language tag)
      3. Brace-balanced extraction of every '{...}' substring in the response
    """
    import json, re

    def _try_load(s: str):
        try:
            obj = json.loads(s)
        except Exception:
            return None
        if (isinstance(obj, dict)
                and isinstance(obj.get('dimension_a'), dict)
                and isinstance(obj.get('dimension_b'), dict)):
            return obj
        return None

    # 1) Fenced blocks
    for pat in (
        r'```\s*json\s*([\s\S]*?)\s*```',   # ```json ... ```
        r'```\s*JSON\s*([\s\S]*?)\s*```',   # ```JSON ... ```
        r'```\s*([\s\S]*?)\s*```',          # ``` ... ```  (no tag)
    ):
        for m in re.finditer(pat, response):
            inner = m.group(1).strip()
            # Inner might itself be wrapped in a single JSON object preceded by
            # extra text -- delegate to the brace scanner for that.
            obj = _try_load(inner)
            if obj:
                return obj

    # 2) Brace-balanced scan -- find every '{...}' substring and try.
    #    This handles raw JSON returned without fences, or JSON wrapped in
    #    a prose preamble like "Sure, here is the evaluation: { ... }".
    text = response
    starts = [i for i, c in enumerate(text) if c == '{']
    for start in starts:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if escape:
                    escape = False
                elif c == '\\':
                    escape = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    obj = _try_load(candidate)
                    if obj:
                        return obj
                    break
    return None


def parse_psp_augmented_judge_response(response: str):
    """
    Parse the PSP-augmented judge response.
    Returns (dimension_a, dimension_b, style_gaps) or (None, None, []) on failure.

    Robust to:
      - Missing ```json fences (raw JSON in the response)
      - Alternate fence styles (```JSON, plain ```)
      - Prose preamble or trailing commentary around the JSON
      - Multiple JSON blocks (returns the first that has dimension_a + dimension_b)
    """
    if not response:
        return None, None, []
    obj = _extract_dim_dict(response)
    if obj is None:
        return None, None, []
    return obj.get('dimension_a'), obj.get('dimension_b'), obj.get('style_gaps') or []
