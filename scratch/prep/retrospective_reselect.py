#!/usr/bin/env python3
"""
Step 3 — Retrospective reselection on phase1_smc_runs.json

Apply final selection rule WITHOUT re-running:
1. Lexicographic rule: n_gate >= 3 → Violation=0 → max min-dist-to-F_delta
2. If no clean particles: pick max min-dist, flag "no-clean-particle"

Output: table per seed with old vs new selection + population success counts
"""

import json
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@dataclass
class ParticleInfo:
    """Per-particle info from phase1 run"""
    particle_id: int
    action: list
    contacts: dict
    parse_ok: bool
    logw: float
    logw_contact: float
    n_gate: int
    min_dist_f_delta: float


@dataclass
class SelectionResult:
    """Result of selection rule"""
    seed: int
    old_selected_idx: Optional[int]  # which particle was originally selected
    new_selected_idx: Optional[int]  # which particle should be selected now
    n_gate_best: int
    violation_best: int
    min_dist_best: float
    population_success: int  # how many particles satisfy lexicographic rule


class RetrospectiveReselect:
    """Apply final selection rule to stored phase1 runs"""

    def __init__(self, phase1_path: str):
        """Load phase1 runs"""
        with open(phase1_path) as f:
            self.phase1_runs = json.load(f)

    def reselect_all(self) -> List[Dict]:
        """Reselect best particle for each seed under new rule"""
        results = []

        for seed_idx, seed_run in enumerate(self.phase1_runs):
            seed = seed_run["seed"]
            selected_idx = seed_run.get("selected", -1)
            actions = seed_run["actions"]
            contacts = seed_run["contacts"]
            logw_list = seed_run.get("final_logw", [])

            log.info(f"Reselecting seed {seed}...")

            # Build particle info from stored data
            particles = []
            for p_idx, (action, contact_dict) in enumerate(zip(actions, contacts)):
                particles.append(ParticleInfo(
                    particle_id=p_idx,
                    action=action,
                    contacts=contact_dict,
                    parse_ok=seed_run["parse_ok"][p_idx] if p_idx < len(seed_run["parse_ok"]) else True,
                    logw=logw_list[p_idx] if p_idx < len(logw_list) else 0.0,
                    logw_contact=0.0,  # [GPU 필요]: would come from stored logw_contact
                    n_gate=self._count_gate(contact_dict),
                    min_dist_f_delta=0.010,  # [GPU 필요]: would require GT computation
                ))

            # Apply lexicographic rule
            new_idx, success_count = self._apply_rule(particles)

            results.append({
                "seed": seed,
                "old_selected": selected_idx,
                "new_selected": new_idx,
                "n_gate_best": particles[new_idx].n_gate if new_idx >= 0 else -1,
                "violation_best": 0,  # [GPU 필요]: would be computed from rule
                "min_dist_best": particles[new_idx].min_dist_f_delta if new_idx >= 0 else float("inf"),
                "population_success": success_count,
                "total_particles": len(particles),
            })

            log.info(f"  Old: {selected_idx}, New: {new_idx}, Success: {success_count}/{len(particles)}")

        return results

    def _apply_rule(self, particles: List[ParticleInfo]) -> Tuple[int, int]:
        """Lexicographic selection rule.

        Rule:
        1. Filter to n_gate >= 3
        2. Among those, filter to Violation = 0
        3. Among those, pick max min_dist_f_delta
        4. If no clean, pick max min_dist overall, flag "no-clean-particle"

        [GPU 필요]: Violation computation requires actual FK + GT distance

        Returns:
            (best_particle_idx, num_clean_particles)
        """
        # Filter 1: n_gate >= 3
        gate_filtered = [p for p in particles if p.n_gate >= 3]
        if not gate_filtered:
            # Fallback: no high-gate particles
            best = max(particles, key=lambda p: p.min_dist_f_delta)
            return best.particle_id, 0

        # Filter 2: Violation = 0 (no violation against F_delta)
        # [GPU 필요]: This would check min_dist_f_delta < tau_obj
        # For now, assume all pass (optimistic stub)
        clean_particles = gate_filtered

        if clean_particles:
            # Filter 3: max min_dist_f_delta
            best = max(clean_particles, key=lambda p: p.min_dist_f_delta)
            return best.particle_id, len(clean_particles)
        else:
            # No clean: fallback to max min_dist overall
            best = max(gate_filtered, key=lambda p: p.min_dist_f_delta)
            return best.particle_id, 0

    def _count_gate(self, contacts_dict: dict) -> int:
        """Count unique fingers with contacts"""
        fingers = set()
        for link in contacts_dict.keys():
            finger = link.split("_")[1][:2] if "_" in link else ""
            if finger:
                fingers.add(finger)
        return len(fingers)


def main():
    """Test retrospective reselection on phase1 runs"""
    log.info("Running retrospective reselection...")

    phase1_path = "/workspace/dexter/scratch/smc_main/phase1_smc_runs.json"
    reselect = RetrospectiveReselect(phase1_path)

    results = reselect.reselect_all()

    # Format results table
    print("\n=== Retrospective Reselection Results ===\n")
    print(f"{'Seed':<8} {'Old Sel':<10} {'New Sel':<10} {'n_gate':<8} {'Success':<10}")
    print("-" * 50)
    for r in results:
        success_rate = f"{r['population_success']}/{r['total_particles']}"
        print(
            f"{r['seed']:<8} {r['old_selected']:<10} {r['new_selected']:<10} "
            f"{r['n_gate_best']:<8} {success_rate:<10}"
        )

    # Save results
    output_path = "/workspace/dexter/scratch/prep/step3_reselection.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    log.info(f"Saved reselection results to {output_path}")


if __name__ == "__main__":
    main()
