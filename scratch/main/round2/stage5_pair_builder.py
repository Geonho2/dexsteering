"""
Round 2 Stage 5 (lowest priority) — pair_builder.py: scans the full DexGYS
test split, auto-constructs candidate (object, part1, part2) pairs for every
OakBase-joinable category with >=2 parts, precomputes tau_obj per pair using
the same part1-intent-GT + 25th-percentile method established in Phase 1,
and writes eval_set.json + a seed=777 shuffled order.json.

Target/avoid assignment is a simple keyword heuristic (not manually curated
per-pair like rounds 1/2's 9 pairs) -- flagged per-pair as "heuristic_pick"
so a human can review before trusting any of these for a real experiment.

Does NOT generate any new samples (that part of Stage 5 is optional /
lower-priority still and skipped here to keep this a quick, GPU-light pass).

Usage: python scratch/main/round2/stage5_pair_builder.py  (CPU + light GPU for FK)
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scratch/main/lib"))
sys.path.insert(0, str(REPO / "scratch/main/round2/diag"))

from dexter.data.oakbase_grounding import CATE_ID_TO_OAKBASE_CATEGORY, OAKBASE_CATEGORIES  # noqa: E402
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, str(REPO / "scratch/feasibility"))
from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

DATA_ROOT = Path("/root/data/dexgys_final")
CATEGORY_VOCAB = json.loads((REPO / "assets/grounding/category_part_vocab.json").read_text())
GROUNDING_CACHE = Path("/root/data/grounding_cache")
OUT_EVAL_SET = REPO / "scratch/main/round2/eval_set.json"
OUT_ORDER = REPO / "scratch/main/round2/order.json"

DELTA = 0.005

# keyword preference order for picking the "grip" (target/P1) part among a
# category's part_vocab; first match wins. Remaining parts are candidate
# "avoid" targets, preferring the most hazard/function-suggestive keyword.
TARGET_KEYWORDS = ["handle", "grip", "stem", "hilt"]
AVOID_KEYWORDS = ["blade", "tip", "head", "bowl", "lens", "nozzle", "trigger",
                  "spout", "bit", "bulb", "jaw", "bristle"]


def pick_target_avoid(parts):
    """parts: list of canonical part names for one category. Returns
    (target, avoid, heuristic_note) or None if no reasonable split found."""
    def find(keywords):
        for kw in keywords:
            for p in parts:
                if kw in p.lower():
                    return p
        return None

    target = find(TARGET_KEYWORDS)
    avoid = find(AVOID_KEYWORDS)
    if target and avoid and target != avoid:
        return target, avoid, "keyword_match"
    # fallback: first two distinct parts alphabetically, EXCLUDING whichever
    # part a keyword already claimed (target or avoid), so a part that
    # happens to match an avoid-keyword substring (e.g. "headband" contains
    # "head") can't also get reused as the fallback target, and vice versa.
    claimed = {p for p in (target, avoid) if p is not None}
    remaining = sorted(set(parts) - claimed)
    t = target
    a = avoid
    if t is None:
        t = remaining[0] if remaining else None
        remaining = remaining[1:]
    if a is None:
        a = next((p for p in remaining if p != t), None)
    if t and a and t != a:
        return t, a, "fallback_alphabetical" if (target is None or avoid is None) else "keyword_match"
    return None


def fk_all(hand_model, link_local, actions, chunk=16):
    fk_parts = None
    for st in range(0, len(actions), chunk):
        c = fk_link_points(hand_model, actions[st:st + chunk], link_local)
        if fk_parts is None:
            fk_parts = {k: [v] for k, v in c.items()}
        else:
            for k, v in c.items():
                fk_parts[k].append(v)
    return {k: np.concatenate(v, axis=0) for k, v in fk_parts.items()}


def per_link_min(fk, tree):
    return {k: tree.query(v.reshape(-1, 3))[0].reshape(v.shape[:2]).min(axis=1) for k, v in fk.items()}


def compute_tau_obj(scene, category, oakbase_name, target, avoid, hand_model, link_local):
    """Same method as Phase 1-2: keyword-filtered part1-intent GT (stripping
    the object's own category-name occurrence per the trigger_sprayer/
    lotion_pump fix), FK real distances, n>=5 25th pctile / 2<=n<5 min /
    n<2 fixed 10mm+flag."""
    part_pts, part_labels = load_oakbase_part_points(category, oakbase_name)
    P1 = part_pts[part_labels == target]
    F = part_pts[part_labels == avoid]
    if len(P1) == 0 or len(F) == 0:
        return None
    P1_tree = cKDTree(P1)
    F_delta = F[P1_tree.query(F)[0] > DELTA]
    if len(F_delta) == 0:
        return None
    Fd_tree = cKDTree(F_delta)

    qpath = DATA_ROOT / "data" / scene / "queries.json"
    gpath = DATA_ROOT / "data" / scene / "grasps.json"
    if not qpath.exists() or not gpath.exists():
        return None
    queries = json.loads(qpath.read_text())[0]["queries"]
    grasps = json.loads(gpath.read_text())
    if len(queries) != len(grasps):
        return dict(n_gt=0, tau_rule="pairing_mismatch_flag", tau_obj_mm=None)

    tkw = target.split("_", 1)[-1].lower()
    akw = avoid.split("_", 1)[-1].lower()
    gt_idx = [i for i, q in enumerate(queries) if tkw in q.lower() and akw not in q.lower()]
    n_gt = len(gt_idx)
    if n_gt == 0:
        return dict(n_gt=0, tau_rule="no_gt_flag", tau_obj_mm=None)

    actions = np.array([grasps[i] for i in gt_idx], dtype=np.float32)[:, :28]
    fk = fk_all(hand_model, link_local, actions)
    min_dF = np.stack(list(per_link_min(fk, Fd_tree).values())).min(axis=0)

    if n_gt >= 5:
        tau = float(np.percentile(min_dF, 25))
        rule = "n>=5: 25th percentile"
    elif n_gt >= 2:
        tau = float(min_dF.min())
        rule = "2<=n<5: min"
    else:
        tau = 0.010
        rule = "n<2: fixed 10mm + flag"
    return dict(n_gt=n_gt, tau_rule=rule, tau_obj_mm=tau * 1000)


def main():
    train = json.loads((DATA_ROOT / "train.json").read_text())
    from collections import Counter, defaultdict
    cate_counts = Counter(e["cate_id"] for e in train)
    cate_to_objs = defaultdict(Counter)
    for e in train:
        cate_to_objs[e["cate_id"]][e["obj_id"]] += 1

    manifest = json.loads((GROUNDING_CACHE / "manifest.json").read_text())["objects"]
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    eval_set = []
    for cate_id in cate_counts:
        oakbase_cat = CATE_ID_TO_OAKBASE_CATEGORY.get(cate_id, cate_id)
        if oakbase_cat not in OAKBASE_CATEGORIES:
            continue
        parts = CATEGORY_VOCAB.get(oakbase_cat, [])
        if len(parts) < 2:
            continue
        picked = pick_target_avoid(parts)
        if picked is None:
            continue
        target, avoid, heuristic_note = picked

        # representative scene: most-GT joinable object for this cate_id
        joinable = [(oid, cnt) for oid, cnt in cate_to_objs[cate_id].items()
                    if oid in manifest and manifest[oid]["status"] == "ok"]
        if not joinable:
            continue
        joinable.sort(key=lambda x: -x[1])
        scene, n_gt_scene = joinable[0]
        info = manifest[scene]

        tau_info = compute_tau_obj(scene, oakbase_cat, info["name"], target, avoid, hand_model, link_local)

        eval_set.append(dict(
            cate_id=cate_id, oakbase_category=oakbase_cat, scene=scene,
            oakbase_name=info["name"], target=target, avoid=avoid,
            heuristic_note=heuristic_note, part_vocab=parts,
            n_train_total=cate_counts[cate_id], n_joinable_objs=len(joinable),
            tau_obj=tau_info,
        ))

    print(f"built {len(eval_set)} candidate pairs from {len(cate_counts)} test-split categories", flush=True)
    for e in eval_set:
        tau = e["tau_obj"]
        tau_str = (f"tau_obj={tau['tau_obj_mm']:.2f}mm({tau['tau_rule']}, n={tau['n_gt']})"
                   if tau and tau.get("tau_obj_mm") is not None
                   else f"tau_obj=N/A({tau['tau_rule'] if tau else 'no_F_delta'})")
        print(f"  {e['cate_id']:18s} scene={e['scene']:10s} target={e['target']:25s} "
              f"avoid={e['avoid']:20s} ({e['heuristic_note']}) {tau_str}", flush=True)

    OUT_EVAL_SET.write_text(json.dumps(eval_set, indent=2))

    rng = np.random.default_rng(777)
    order = rng.permutation(len(eval_set)).tolist()
    OUT_ORDER.write_text(json.dumps(dict(seed=777, order=order,
                                          cate_ids_in_order=[eval_set[i]["cate_id"] for i in order]), indent=2))
    print(f"\nsaved -> {OUT_EVAL_SET}\nsaved -> {OUT_ORDER}", flush=True)


if __name__ == "__main__":
    main()
