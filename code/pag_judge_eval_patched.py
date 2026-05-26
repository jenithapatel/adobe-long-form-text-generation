"""
pag_judge_eval.py -- Final LLM-as-judge evaluation prompt, applied uniformly
across ALL generation methods.

(Patched: parse_final_eval_response is now robust to missing/alternate fences
and prose-wrapped JSON. Drop this file in as pag_judge_eval.py.)

The judge model is a SEPARATE Azure deployment from the generation model.
Configure it via Colab Secrets (or your local notebook 04 config cell):
    JUDGE_OPENAI_KEY      Azure API key for the judge deployment
    JUDGE_ENDPOINT        e.g. "https://my-judge-resource.openai.azure.com/"
    JUDGE_API_VERSION     e.g. "2024-08-01-preview"
    JUDGE_DEPLOYMENT      deployment name of the judge model

Rubric dimensions:
    Dimension A -- Stylistic Fidelity (scored vs ground truth as style anchor)
        A1. Lexical Match
        A2. Syntactic Match
        A3. Tone & Formality
        A4. Discourse & Structure
        A5. Formatting

    Dimension B -- Task Quality (scored vs ground truth)
        B1. Content Coverage
        B2. Factual Consistency
        B3. Fluency & Coherence
        B4. Length Appropriateness

Both dimensions use the ground truth as the single evaluation anchor.
"""

from __future__ import annotations
from typing import List, Dict


# -- FINAL EVALUATION PROMPT -------------------------------------------------

FINAL_EVAL_PROMPT = """You are an expert writing evaluator performing a final blind evaluation of a generated text output.

=======================
TASK REMINDER
=======================
Task type: {task_type}
Task input:
{task_input}

=======================
GENERATED OUTPUT
(the text to evaluate)
=======================
{generated_output}

=======================
GROUND TRUTH
(what the author actually wrote for this task -- evaluation anchor for both dimensions)
=======================
{ground_truth}

=======================
EVALUATION INSTRUCTIONS
=======================
Score the generated output on all criteria below using a 1-5 scale.
Both dimensions use the ground truth as the evaluation anchor.

Scoring scale:
  1 = Poor  |  2 = Below average  |  3 = Adequate  |  4 = Good  |  5 = Excellent

DIMENSION A -- STYLISTIC FIDELITY (compare generated output to the ground truth as style reference):
  A1. Lexical Match         -- vocabulary is entirely generic with no overlap with ground truth (1) -> word choices indistinguishable from ground truth (5)
  A2. Syntactic Match       -- sentence length and voice are opposite to ground truth (1) -> length, complexity, and voice indistinguishable from ground truth (5)
  A3. Tone & Formality      -- register is completely wrong relative to ground truth (1) -> formality, hedging, and certainty stance indistinguishable from ground truth (5)
  A4. Discourse & Structure -- no recognizable transitions or paragraph density relative to ground truth (1) -> discourse organization indistinguishable from ground truth (5)
  A5. Formatting            -- formatting is opposite to the ground truth (1) -> bullets, headers, and prose structure indistinguishable from ground truth (5)

DIMENSION B -- TASK QUALITY (compare generated output to the ground truth):
  B1. Content Coverage      -- most key information from the ground truth is missing (1) -> all key information present and well-represented (5)
  B2. Factual Consistency   -- multiple facts invented or contradicting the task input (1) -> every factual claim grounded in and verifiable from the task input (5)
  B3. Fluency & Coherence   -- incoherent or very hard to follow (1) -> fully fluent, internally consistent, logically well-structured (5)
  B4. Length Appropriateness -- deviates from ground truth length by more than 50% (1) -> within ~10% of ground truth length with no padding or truncation (5)

Return ONLY the following JSON. You may wrap it in a ```json fenced block or return it raw -- either is fine.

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
  "weakest_criteria": ["...", "..."],
  "evaluation_notes": "..."
}}
```
"""


# -- Helpers -----------------------------------------------------------------

TASK_TYPE_DESCRIPTIONS = {
    "generation_abstract":    "abstract for a research paper given the title and key items",
    "topic_writing":          "a Reddit-style topic post given a summary",
    "product_review_writing": "a product review given the rating, summary, and product description",
}


def build_final_eval_prompt(
    task_input: str,
    task: str,
    generated_output: str,
    ground_truth: str,
) -> str:
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return FINAL_EVAL_PROMPT.format(
        task_type=task_type,
        task_input=task_input,
        generated_output=generated_output,
        ground_truth=ground_truth,
    )


def parse_final_eval_response(response: str):
    """Parse the final eval response into (dimension_a_dict, dimension_b_dict).

    Returns (None, None) if parsing fails -- caller should log and skip.

    Robust to:
      - Missing ```json fences (raw JSON in the response)
      - Alternate fence styles (```JSON, plain ```)
      - Prose preamble or trailing commentary around the JSON
      - Multiple JSON blocks (returns the first that has dimension_a + dimension_b)
    """
    import json, re
    if not response:
        return None, None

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
        r'```\s*json\s*([\s\S]*?)\s*```',
        r'```\s*JSON\s*([\s\S]*?)\s*```',
        r'```\s*([\s\S]*?)\s*```',
    ):
        for m in re.finditer(pat, response):
            obj = _try_load(m.group(1).strip())
            if obj:
                return obj.get('dimension_a'), obj.get('dimension_b')

    # 2) Brace-balanced scan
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
                    obj = _try_load(text[start:i + 1])
                    if obj:
                        return obj.get('dimension_a'), obj.get('dimension_b')
                    break
    return None, None
