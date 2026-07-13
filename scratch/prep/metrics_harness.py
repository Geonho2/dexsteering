#!/usr/bin/env python3
"""
Step 2 Evaluation Harness — CPU-only metrics computation.

Input: saved grasp samples (contacts + action) from Grade A/C + OakBase GT labels
Output: per-sample JSON {FCR, Avoid, TCR, n_gate, Violation, Intent, min_dist_F_delta, flags}

[GPU 필요]: SimSuccess (Isaac Gym simulation) — stub only
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@dataclass
class MetricsSample:
    """Per-sample metrics output"""
    sample_idx: int
    obj: str
    scene: str
    condition: str  # A or C
    prompt: str

    # Core metrics
    fcr: Optional[float]  # lower better [0,1], or None if C(a)=∅
    avoid: int  # binary: 1 if C(a)∩F_delta = ∅, else 0
    tcr: Optional[float]  # target contact rate [0,1]

    # Debug/selection
    n_gate: int  # fingers within 5mm of object
    violation: int  # 1 if min_dist(C(a), F_delta) < tau_obj, else 0
    min_dist_f_delta: float  # minimum distance to forbidden region
    intent_pass: int  # 1 if Intent rule satisfied, else 0

    # Flags
    empty_c_flag: bool  # True if C(a)=∅
    no_clean_particle: bool  # True if no clean (violation=0) particles

    # Auxiliary
    checkpoint: Optional[str]
    timestamp: str = "2026-07-10"


class ContactsHandler:
    """Parse and manage contact definitions"""

    def __init__(self, contact_points_path: str = "assets/shadowhand/contact_points.json"):
        """Load canonical contact point locations.

        Args:
            contact_points_path: path to contact_points.json from repo
        """
        with open(contact_points_path) as f:
            self.canonical = json.load(f)

        # Map shorthand "rh_ffmiddle" -> "robot0:ffmiddle_child"
        self.shorthand_to_link = {}
        self.link_to_shorthand = {}
        for link in self.canonical.keys():
            # robot0:ffmiddle_child -> rh_ffmiddle
            if ":" in link:
                parts = link.split(":")
                link_name = parts[1].replace("_child", "")
                shorthand = f"rh_{link_name}"
                self.shorthand_to_link[shorthand] = link
                self.link_to_shorthand[link] = shorthand

    def get_contact_points(self, link_shorthand: str) -> np.ndarray:
        """Get contact point positions for a finger link.

        Args:
            link_shorthand: e.g., "rh_ffmiddle" or "rh_thdistal"

        Returns:
            (N, 3) array of contact point positions in link frame
        """
        link_full = self.shorthand_to_link.get(link_shorthand)
        if link_full is None:
            raise ValueError(f"Unknown link: {link_shorthand}")

        points = self.canonical.get(link_full, [])
        if not points:
            return np.array([]).reshape(0, 3)

        return np.array(points, dtype=np.float32)


class FKStub:
    """Stub forward kinematics.

    [GPU 필요]: Real FK requires loading ShadowHandModel, computing poses
    For now, this returns dummy contact points — used only for structure validation.
    """

    def __init__(self):
        self.contacts_handler = ContactsHandler()

    def compute_hand_mesh(self, action: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute hand mesh contact points from action vector.

        Args:
            action: (28,) vector of joint angles

        Returns:
            {link_shorthand: (N, 3) contact points in world frame}

        [GPU 필요]: This requires actual FK + pose transforms
        """
        # Stub: return canonical points (not transformed)
        hand_mesh = {}
        for link in [
            "rh_ffdistal", "rh_ffmiddle", "rh_ffproximal",
            "rh_mfdistal", "rh_mfmiddle", "rh_mfproximal",
            "rh_rfdistal", "rh_rfmiddle", "rh_rfproximal",
            "rh_lfdistal", "rh_lfmiddle",
            "rh_thdistal", "rh_thmiddle",
        ]:
            try:
                hand_mesh[link] = self.contacts_handler.get_contact_points(link)
            except ValueError:
                pass

        return hand_mesh


class MetricsCompute:
    """Compute per-sample metrics"""

    DISTANCE_THRESHOLD = 0.005  # 5mm in meters

    def __init__(self):
        self.fk = FKStub()

    def compute_sample(
        self,
        sample: dict,
        obj_gt: dict,  # {P1: [...], F: [...], obj: [...]}
        tau_obj: float = 0.010,  # 10mm default (subject to GT sanity)
    ) -> MetricsSample:
        """Compute all metrics for one sample.

        Args:
            sample: from stored JSON (has contacts, action, etc.)
            obj_gt: ground truth labels for object
            tau_obj: forbidden distance threshold

        Returns:
            MetricsSample with all computed metrics
        """
        obj = sample["obj"]
        scene = sample["scene"]
        condition = sample["condition"]
        prompt = sample["prompt"]
        action = np.array(sample["action"], dtype=np.float32)
        contacts_dict = sample["contacts"]

        # [GPU 필요]: Real FK computation
        # For now, stub
        hand_mesh = self.fk.compute_hand_mesh(action)

        # Compute C(a) = points within 5mm of hand mesh
        # [GPU 필요]: This requires actual distance computation to hand mesh
        c_a_points = []
        c_a_indices = []
        for idx, pt in enumerate(obj_gt["obj"]):
            # Stub: mark as contact if in contacts_dict
            if self._is_in_contact(idx, contacts_dict):
                c_a_points.append(pt)
                c_a_indices.append(idx)

        c_a = np.array(c_a_points, dtype=np.float32) if c_a_points else np.array([]).reshape(0, 3)

        # Compute metrics
        empty_c_flag = len(c_a) == 0

        # FCR
        if empty_c_flag:
            fcr = None  # undefined, flag it
        else:
            # Count contacts in forbidden region
            forbidden_contacts = 0
            for pt in c_a:
                for f_pt in obj_gt["F"]:
                    if np.linalg.norm(pt - np.array(f_pt)) < self.DISTANCE_THRESHOLD:
                        forbidden_contacts += 1
                        break
            fcr = forbidden_contacts / len(c_a)

        # Avoid
        avoid = 1 if len(c_a) == 0 or not self._has_overlap_f_delta(c_a, obj_gt) else 0

        # TCR
        target_contacts = sum(
            1 for pt in c_a
            for p_pt in obj_gt["P1"]
            if np.linalg.norm(pt - np.array(p_pt)) < self.DISTANCE_THRESHOLD
        )
        tcr = target_contacts / len(c_a) if c_a.size > 0 else None

        # n_gate: fingers with points < 5mm from object
        n_gate = self._count_active_fingers(contacts_dict)

        # min_dist to F_delta
        min_dist_f_delta = self._min_distance_f_delta(c_a, obj_gt, tau_obj)

        # Violation
        violation = 1 if min_dist_f_delta < tau_obj else 0

        # Intent (stub)
        intent_pass = 1  # [GPU 필요]: actual intent rule

        return MetricsSample(
            sample_idx=sample.get("sample_idx", -1),
            obj=obj,
            scene=scene,
            condition=condition,
            prompt=prompt,
            fcr=fcr,
            avoid=avoid,
            tcr=tcr,
            n_gate=n_gate,
            violation=violation,
            min_dist_f_delta=min_dist_f_delta,
            intent_pass=intent_pass,
            empty_c_flag=empty_c_flag,
            no_clean_particle=False,
            checkpoint=sample.get("checkpoint"),
        )

    def _is_in_contact(self, idx: int, contacts_dict: dict) -> bool:
        """Check if point index is listed in contacts"""
        for link, indices in contacts_dict.items():
            if idx in indices:
                return True
        return False

    def _has_overlap_f_delta(self, c_a: np.ndarray, obj_gt: dict) -> bool:
        """Check if C(a) overlaps with F_delta"""
        # F_delta = {q ∈ F : d(q, P1) > 5mm}
        # [GPU 필요]: Proper distance computation
        # Stub: assume no overlap if F is empty
        return False if not obj_gt.get("F") else True

    def _count_active_fingers(self, contacts_dict: dict) -> int:
        """Count fingers with active contact points"""
        active = set()
        for link in contacts_dict.keys():
            # rh_ffmiddle -> ff
            finger = link.split("_")[1][:2] if "_" in link else ""
            if finger:
                active.add(finger)
        return len(active)

    def _min_distance_f_delta(self, c_a: np.ndarray, obj_gt: dict, tau_obj: float) -> float:
        """Minimum distance from C(a) to F_delta region"""
        if c_a.size == 0:
            return float("inf")

        # [GPU 필요]: Proper geometry computation
        # Stub: return tau_obj (neutral)
        return tau_obj


def main():
    """Test harness on a few Grade C samples"""
    log.info("Loading test samples...")

    sample_path = Path("/workspace/dexter/scratch/feasibility/samples/mug_A.json")
    with open(sample_path) as f:
        samples = json.load(f)

    # Stub GT labels for mug
    obj_gt_stub = {
        "P1": [[0, 0, 0]],  # dummy target point
        "F": [[0.1, 0.1, 0.1]],  # dummy forbidden point
        "obj": [[i*0.01, i*0.01, i*0.01] for i in range(10)],  # dummy object cloud
    }

    compute = MetricsCompute()
    results = []

    for sample in samples[:3]:
        sample["sample_idx"] = len(results)
        result = compute.compute_sample(sample, obj_gt_stub)
        results.append(asdict(result))
        log.info(f"  Sample {result.sample_idx}: FCR={result.fcr}, Avoid={result.avoid}, n_gate={result.n_gate}")

    # Save results
    output_path = Path("/workspace/dexter/scratch/prep/test_metrics.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    log.info(f"Saved {len(results)} results to {output_path}")


if __name__ == "__main__":
    main()
