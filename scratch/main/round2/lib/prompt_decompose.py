"""
Round 2 Stage 0-2 — connects scratch/prep/template_parser.py (rule-based, no
LLM) to the actual pair pipeline: prompt_C -> {grip_prompt, avoid_part_canon}.

The parser's regex only captures a single \\w+ token per part (no multi-word
support), so multi-word canonical part names (e.g. "bottle_body",
"bulb_and_reflector") are only ever partially captured ("bottle", "bulb").
Resolution here is substring matching of the captured word against the
object's known category_part_vocab entries -- this is deliberately NOT a
regex fix (task scope: "파싱 실패는 폴백+플래그", not "파서 고치기"), so
genuine parse failures (e.g. wineglass's prompt_C, which doesn't match any of
the parser's 4 templates at all) surface as real fallback+flag events, which
is itself a diagnostic finding.

On any failure (no regex match, or captured word doesn't substring-match any
known part for that category), falls back to the pair's hand-specified
target/avoid (round1 behavior) and sets used_fallback=True + a reason string.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from template_parser import RuleBasedParser  # noqa: E402

_parser = RuleBasedParser()


@dataclass
class DecomposeResult:
    prompt_C: str
    parse_ok: bool
    pattern_id: int
    grasping_part_raw: str
    forbidden_part_raw: str
    resolved_target: str          # canonical part name actually used
    resolved_avoid: str           # canonical part name actually used
    grip_prompt: str              # reconstructed "prompt A" for decompose-C generation
    used_fallback: bool
    fallback_reason: str          # "" if used_fallback is False


def _substring_match(word: str, canonical_vocab: list) -> str | None:
    if not word:
        return None
    word = word.lower()
    for canon in canonical_vocab:
        if word in canon.lower():
            return canon
    return None


def decompose(pair_name: str, obj_display_name: str, prompt_C: str,
              known_target: str, known_avoid: str, category_part_vocab: list) -> DecomposeResult:
    """category_part_vocab: e.g. ['bottle_body', 'trigger', ...] for this pair's
    OakBase category (from assets/grounding/category_part_vocab.json)."""
    result = _parser.parse(prompt_C)

    if not result.parse_ok:
        return DecomposeResult(
            prompt_C=prompt_C, parse_ok=False, pattern_id=result.pattern_id,
            grasping_part_raw="", forbidden_part_raw="",
            resolved_target=known_target, resolved_avoid=known_avoid,
            grip_prompt=f"To use a {obj_display_name}, grip the {known_target.split('_', 1)[-1]}.",
            used_fallback=True, fallback_reason="no_pattern_match",
        )

    target_match = _substring_match(result.grasping_part, category_part_vocab)
    avoid_match = _substring_match(result.forbidden_part, category_part_vocab) if result.forbidden_part else None

    if target_match is None or avoid_match is None:
        reason = []
        if target_match is None:
            reason.append(f"grasping_part={result.grasping_part!r} unmapped")
        if avoid_match is None:
            reason.append(f"forbidden_part={result.forbidden_part!r} unmapped")
        return DecomposeResult(
            prompt_C=prompt_C, parse_ok=True, pattern_id=result.pattern_id,
            grasping_part_raw=result.grasping_part, forbidden_part_raw=result.forbidden_part,
            resolved_target=known_target, resolved_avoid=known_avoid,
            grip_prompt=f"To use a {obj_display_name}, grip the {known_target.split('_', 1)[-1]}.",
            used_fallback=True, fallback_reason="; ".join(reason),
        )

    return DecomposeResult(
        prompt_C=prompt_C, parse_ok=True, pattern_id=result.pattern_id,
        grasping_part_raw=result.grasping_part, forbidden_part_raw=result.forbidden_part,
        resolved_target=target_match, resolved_avoid=avoid_match,
        grip_prompt=f"To use a {obj_display_name}, grip the {result.grasping_part}.",
        used_fallback=False, fallback_reason="",
    )
