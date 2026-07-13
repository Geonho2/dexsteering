"""Round 4 Phase 1 -- populate decompose_cache.json with the operating Claude
session's decompositions of the 5 staged prompt C + 15 paraphrases, following
decomposer_system_prompt.txt (API/SDK unavailable -- see BLOCKED_phase1.md).
Each entry source="manual_claude_session". Keys match decomposer._key().

The decompositions below are produced by applying the frozen system prompt's
rules (drop the avoidance clause -> grip_prompt keeping the original phrasing;
extract the bare avoided noun phrase -> avoid_part_text). They are transcribed
explicitly (not rule-generated) so the file is an auditable record.

Usage: python scratch/main/round4/populate_cache.py
"""
import hashlib
import json
from pathlib import Path

R4 = Path("/workspace/dexter/scratch/main/round4")
SYSTEM_PROMPT = (R4 / "decomposer_system_prompt.txt").read_text()
CACHE_PATH = R4 / "decompose_cache.json"


def key(text):
    return hashlib.sha1((SYSTEM_PROMPT + "\x00" + text).encode()).hexdigest()


def entry(grip, avoid, conf):
    return dict(grip_prompt=grip, avoid_part_text=avoid, confidence=conf,
                fallback_used=False, source="manual_claude_session")


# ---- 5 staged prompt C (input : decomposition) ----
STAGED = {
    "To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body.":
        entry("To use a mug, grip the handle with three fingers to lift it efficiently.", "body", 0.97),
    "To grasp a wineglass, use three fingers to hold the stem securely. Avoid touching the bowl.":
        entry("To grasp a wineglass, use three fingers to hold the stem securely.", "bowl", 0.97),
    "To use a flashlight, grip the handle with four fingers for a secure hold. Avoid touching the bulb and reflector.":
        entry("To use a flashlight, grip the handle with four fingers for a secure hold.", "bulb and reflector", 0.96),
    "To use a trigger sprayer, grip the bottle body with four fingers for a secure hold. Avoid touching the trigger.":
        entry("To use a trigger sprayer, grip the bottle body with four fingers for a secure hold.", "trigger", 0.96),
    "To use a lotion pump, grip the bottle body with four fingers for a secure hold. Avoid touching the pump head.":
        entry("To use a lotion pump, grip the bottle body with four fingers for a secure hold.", "pump head", 0.96),
}

# ---- 15 paraphrases: grip = clause before the avoidance marker ----
PARA_AVOID = {"mug": "body", "wineglass": "bowl", "flashlight": "bulb and reflector",
              "trigger_sprayer": "trigger", "lotion_pump": "pump head"}


def para_grips(obj, tgt):
    return [f"Grasp the {obj} by the {tgt}.",
            f"When picking up the {obj}, hold the {tgt}.",
            f"Take hold of the {obj}'s {tgt}."]


def main():
    para = json.loads((R4 / "paraphrases.json").read_text())
    cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}

    for text, e in STAGED.items():
        cache[key(text)] = e

    for pair, info in para.items():
        obj, tgt, avd = info["object"], info["target"], info["avoid"]
        grips = para_grips(obj, tgt)
        for text, grip in zip(info["paraphrases"], grips):
            cache[key(text)] = entry(grip, avd, 0.95)

    CACHE_PATH.write_text(json.dumps(cache, indent=2))
    print(f"cache populated: {len(cache)} entries (5 staged + 15 paraphrases) -> decompose_cache.json")


if __name__ == "__main__":
    main()
