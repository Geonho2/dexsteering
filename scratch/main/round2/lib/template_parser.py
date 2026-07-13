#!/usr/bin/env python3
"""
Step 3 — Rule-based template parser (LLM-free).

Patterns:
- "grasp the {obj} by the {p1}, avoid touching the {p2}"
- "grasp the {obj} with the {p1}, avoid the {p2}"
- "use {p1} to grab the {obj} without touching {p2}"
- "grab the {obj} using {p1}, don't touch the {p2}"

Output: {prompt_A, forbidden_part}
"""

import json
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class ParseResult:
    """Parsed prompt structure"""
    original_prompt: str
    obj: str
    grasping_part: str
    forbidden_part: str
    pattern_id: int
    parse_ok: bool


class RuleBasedParser:
    """Template-based prompt parsing — no LLM required"""

    # Canonical finger names in system
    CANONICAL_FINGERS = {
        "ff": ["index", "index_finger", "forefinger"],
        "mf": ["middle", "middle_finger"],
        "rf": ["ring", "ring_finger"],
        "lf": ["little", "pinky"],
        "th": ["thumb"],
    }

    # Reverse mapping
    FINGER_TO_CANONICAL = {}
    for canonical, aliases in CANONICAL_FINGERS.items():
        for alias in aliases:
            FINGER_TO_CANONICAL[alias.lower()] = canonical

    # Pattern templates
    PATTERNS = [
        # Pattern 0: "To use {obj}, grip the {p1}...avoid [touching] the {p2}"
        {
            "id": 0,
            "template": r"[Tt]o\s+use\s+(?:a\s+)?(\w+),\s+grip\s+(?:the\s+)?(\w+).*?[Aa]void\s+(?:touching\s+)?(?:the\s+)?(\w+)",
            "groups": ("obj", "grasping_part", "forbidden_part"),
        },
        # Pattern 1: "To use {obj}, grip the {p1}..." (no avoid — condition A)
        {
            "id": 1,
            "template": r"[Tt]o\s+use\s+(?:a\s+)?(\w+),\s+grip\s+(?:the\s+)?(\w+)",
            "groups": ("obj", "grasping_part", None),
        },
        # Pattern 2: "grasp the {obj} by the {p1}, avoid touching the {p2}"
        {
            "id": 2,
            "template": r"grasp\s+(?:the\s+)?(\w+)\s+by\s+(?:the\s+)?(\w+),?\s+avoid\s+(?:touching\s+)?(?:the\s+)?(\w+)",
            "groups": ("obj", "grasping_part", "forbidden_part"),
        },
        # Pattern 3: "grasp the {obj} with the {p1}, avoid the {p2}"
        {
            "id": 3,
            "template": r"grasp\s+(?:the\s+)?(\w+)\s+with\s+(?:the\s+)?(\w+),?\s+avoid\s+(?:the\s+)?(\w+)",
            "groups": ("obj", "grasping_part", "forbidden_part"),
        },
    ]

    def parse(self, prompt: str) -> Optional[ParseResult]:
        """Parse prompt into components.

        Args:
            prompt: e.g., "To use a mug, grip the handle...avoid touching the body"

        Returns:
            ParseResult with extracted parts, or None if no match
        """
        prompt_lower = prompt.lower()

        for pattern in self.PATTERNS:
            match = re.search(pattern["template"], prompt_lower, re.DOTALL)
            if match:
                groups = pattern["groups"]
                data = {}
                for i, group_name in enumerate(groups):
                    if group_name is not None and i + 1 <= len(match.groups()):
                        data[group_name] = match.group(i + 1)

                # Normalize finger names
                grasping_part = self._normalize_finger(data.get("grasping_part", ""))
                forbidden_part = self._normalize_finger(data.get("forbidden_part", "")) if data.get("forbidden_part") else ""

                return ParseResult(
                    original_prompt=prompt,
                    obj=data.get("obj", ""),
                    grasping_part=grasping_part,
                    forbidden_part=forbidden_part,
                    pattern_id=pattern["id"],
                    parse_ok=True,
                )

        return ParseResult(
            original_prompt=prompt,
            obj="",
            grasping_part="",
            forbidden_part="",
            pattern_id=-1,
            parse_ok=False,
        )

    def _normalize_finger(self, finger_str: str) -> str:
        """Normalize finger name to canonical form.

        Examples:
            "thumb" -> "th"
            "index finger" -> "ff"
        """
        if not finger_str:
            return ""

        # Check direct mapping
        canonical = self.FINGER_TO_CANONICAL.get(finger_str.lower())
        if canonical:
            return canonical

        # Partial match (e.g., "index" -> "ff", "middle" -> "mf")
        for alias, canonical in self.FINGER_TO_CANONICAL.items():
            if alias in finger_str.lower():
                return canonical

        return finger_str.lower()


def test_parser():
    """Unit test parser on template variants"""
    parser = RuleBasedParser()

    test_prompts = [
        "grasp the mug by the thumb, avoid touching the handle",
        "grasp the wineglass with the index finger, avoid the bowl",
        "use the middle finger to grab the knife without touching the blade",
        "grab the cup using the thumb, don't touch the lid",
        "grasp the mug by the index, avoid touching the handle",
    ]

    print("=== Parser Unit Tests ===\n")
    for prompt in test_prompts:
        result = parser.parse(prompt)
        print(f"Prompt: {prompt}")
        print(f"  -> obj={result.obj}, grasp={result.grasping_part}, "
              f"forbid={result.forbidden_part}, ok={result.parse_ok}")
        if not result.parse_ok:
            print(f"  ⚠ PARSE FAILED (pattern_id={result.pattern_id})")
        print()


def test_with_samples():
    """Test on actual stored samples"""
    parser = RuleBasedParser()

    sample_path = "/workspace/dexter/scratch/smc_main/samples/mug_A.json"
    with open(sample_path) as f:
        samples = json.load(f)

    print("=== Parser Tests on Stored Samples ===\n")
    success = 0
    for i, sample in enumerate(samples[:5]):
        prompt = sample.get("prompt", "")
        result = parser.parse(prompt)
        success += 1 if result.parse_ok else 0

        print(f"Sample {i}:")
        print(f"  Prompt: {prompt}")
        print(f"  Parsed: obj={result.obj}, grasp={result.grasping_part}, "
              f"forbid={result.forbidden_part} ({'✓' if result.parse_ok else '✗'})")
        print()

    print(f"Success rate: {success}/5")


if __name__ == "__main__":
    test_parser()
    print("\n" + "="*60 + "\n")
    test_with_samples()
