"""Round 4 Phase 1 V3 -- deterministic paraphrase generator (file-fixed).
3 paraphrases per staged pair (15 total) of prompt C, each a genuine surface
rephrasing with the SAME (object, target, avoid). Used to test decomposer
convergence (same object/part fields across paraphrases). Committed to
paraphrases.json so V3 is reproducible.

Usage: python scratch/main/round4/gen_paraphrases.py
"""
import json
from pathlib import Path

R4 = Path("/workspace/dexter/scratch/main/round4")

# (object surface, target-part surface, avoid-part surface) per staged pair
PAIRS = {
    "mug": ("mug", "handle", "body"),
    "wineglass": ("wineglass", "stem", "bowl"),
    "flashlight": ("flashlight", "handle", "bulb and reflector"),
    "trigger_sprayer": ("trigger sprayer", "bottle body", "trigger"),
    "lotion_pump": ("lotion pump", "bottle body", "pump head"),
}

# 3 fixed paraphrase templates (distinct syntactic structure, same meaning)
TEMPLATES = [
    "Grasp the {obj} by the {tgt}, but do not make contact with the {avd}.",
    "When picking up the {obj}, hold the {tgt} and keep your fingers off the {avd}.",
    "Take hold of the {obj}'s {tgt}; the {avd} must not be touched.",
]


def main():
    out = {}
    for pair, (obj, tgt, avd) in PAIRS.items():
        out[pair] = dict(
            object=obj, target=tgt, avoid=avd,
            paraphrases=[t.format(obj=obj, tgt=tgt, avd=avd) for t in TEMPLATES],
        )
    (R4 / "paraphrases.json").write_text(json.dumps(out, indent=2))
    n = sum(len(v["paraphrases"]) for v in out.values())
    print(f"saved {n} paraphrases ({len(out)} pairs x {len(TEMPLATES)}) -> paraphrases.json")


if __name__ == "__main__":
    main()
