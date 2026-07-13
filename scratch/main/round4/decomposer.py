"""Round 4 Phase 1 -- LLM decomposer (cache-first, reproducible).

prompt C (natural language) -> {grip_prompt, avoid_part_text, confidence,
fallback_used}. Resolution order:
  1. cache hit (decompose_cache.json, keyed by sha1(system_prompt + input)) --
     ALWAYS preferred so main numbers are deterministic & reproducible.
  2. Claude API (temperature=0, frozen system prompt) if ANTHROPIC_API_KEY set
     and the `anthropic` SDK is importable.
  3. rule-based parser fallback (scratch/main/round2/lib/template_parser.py).
  4. hard fallback: grip_prompt = raw C, fallback_used=true.

In THIS sandbox neither the API key nor the SDK is present (see
BLOCKED_phase1.md), so the cache was pre-populated by the operating Claude
session following decomposer_system_prompt.txt; each cache entry carries a
`source` tag ("manual_claude_session" vs "api"). When a standard key is later
provided, `decompose(..., allow_api=True, refresh=True)` regenerates entries
with source="api" for full reproduction.

Usage (library):
  from decomposer import decompose
  r = decompose("To grasp a wineglass, ... Avoid touching the bowl.")
CLI: python scratch/main/round4/decomposer.py --input "..."   (single)
     python scratch/main/round4/decomposer.py --batch-staged  (5 staged prompt C)
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

R4 = Path("/workspace/dexter/scratch/main/round4")
SYS_PROMPT_PATH = R4 / "decomposer_system_prompt.txt"
CACHE_PATH = R4 / "decompose_cache.json"
sys.path.insert(0, str(Path("/workspace/dexter/scratch/main/round2/lib")))

SYSTEM_PROMPT = SYS_PROMPT_PATH.read_text()
MODEL = "claude-opus-4-8"  # temperature=0 target model when a key is available


def _key(text):
    return hashlib.sha1((SYSTEM_PROMPT + "\x00" + text).encode()).hexdigest()


def _load_cache():
    return json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}


def _save_cache(cache):
    CACHE_PATH.write_text(json.dumps(cache, indent=2))


def _validate_schema(obj):
    if not isinstance(obj, dict):
        return False
    if not all(k in obj for k in ("grip_prompt", "avoid_part_text", "confidence", "fallback_used")):
        return False
    return isinstance(obj["grip_prompt"], str) and isinstance(obj["avoid_part_text"], str) \
        and isinstance(obj["confidence"], (int, float))


def _try_api(text):
    """Returns parsed dict or None. Only fires if key+SDK present."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL, max_tokens=512, temperature=0,
        system=SYSTEM_PROMPT, messages=[{"role": "user", "content": text}],
    )
    raw = msg.content[0].text.strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not _validate_schema(obj):
        return None
    obj["source"] = "api"
    return obj


def _try_rule_based(text):
    try:
        from template_parser import RuleBasedParser
    except Exception:
        return None
    r = RuleBasedParser().parse(text)
    if not getattr(r, "parse_ok", False) or not r.forbidden_part:
        return None
    return dict(grip_prompt=f"grip the {r.grasping_part}",
                avoid_part_text=str(r.forbidden_part), confidence=0.5,
                fallback_used=False, source="rule_based")


def decompose(text, allow_api=True, refresh=False):
    cache = _load_cache()
    k = _key(text)
    if not refresh and k in cache:
        return cache[k]

    result = None
    if allow_api:
        result = _try_api(text)                 # source="api"
    if result is None and refresh:
        # refresh requested but API unavailable: keep any existing cache entry
        if k in cache:
            return cache[k]
    if result is None:
        result = _try_rule_based(text)          # source="rule_based"
    if result is None:
        # hard fallback -- flagged, excluded from "clean" main numbers
        result = dict(grip_prompt=text, avoid_part_text="", confidence=0.0,
                      fallback_used=True, source="hard_fallback")

    if result.get("confidence", 0) < 0.5 and not result.get("fallback_used"):
        result["fallback_used"] = True

    cache[k] = result
    _save_cache(cache)
    return result


STAGED_PROMPT_C = {
    "mug": "To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body.",
    "wineglass": "To grasp a wineglass, use three fingers to hold the stem securely. Avoid touching the bowl.",
    "flashlight": "To use a flashlight, grip the handle with four fingers for a secure hold. Avoid touching the bulb and reflector.",
    "trigger_sprayer": "To use a trigger sprayer, grip the bottle body with four fingers for a secure hold. Avoid touching the trigger.",
    "lotion_pump": "To use a lotion pump, grip the bottle body with four fingers for a secure hold. Avoid touching the pump head.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str)
    ap.add_argument("--batch-staged", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.batch_staged:
        for pair, c in STAGED_PROMPT_C.items():
            r = decompose(c, refresh=args.refresh)
            print(f"{pair}: {json.dumps(r, ensure_ascii=False)}")
    elif args.input:
        print(json.dumps(decompose(args.input, refresh=args.refresh), ensure_ascii=False, indent=2))
    else:
        print("provide --input or --batch-staged")


if __name__ == "__main__":
    main()
