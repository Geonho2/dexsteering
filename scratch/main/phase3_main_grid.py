"""
Track M / Phase 3 — main grid generation.

Targets: wineglass, flashlight, trigger_sprayer, lotion_pump (staged, main
table) + mug (hard-case, approved demotion -- generated identically, reported
separately in Phase 4). Seeds [0,1,2,3]. Per pair x seed: 4 generation
batches -- gen_A(16), gen_C(16), smc_pred(k=16), smc_oracle(k=16).

Reuse rule: flashlight/trigger_sprayer/lotion_pump's seed-0 gen_A/gen_C came
from Phase-2 screening (scratch/main/{pair}/gen_{A,C}/0/samples.json) and are
NOT regenerated. wineglass/mug have no seed-tagged assets in this structure
(their pre-session assets used a different, non-seed-indexed scheme) so all
4 seeds are generated fresh for them.

SMC: reuses scratch/smc/smc_engine.py's smc_generate()/RewardContext
unchanged (this session's instruction: "선택 규칙과 G_j는 기존 확정 그대로" --
the validated implementation wins over the system-prompt's G_j formula
shorthand). mask variant only swaps which points define F (pred: s_phi
threshold>=0.5 subset of the object cloud; oracle: GT OakBase F labels) --
tau_obj and all evaluation-time quantities stay GT-based regardless (mask
variant is an inference-time-only substitution, per Gate 0's frozen defs).

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/main/phase3_main_grid.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "scratch/main/lib"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "scratch/smc"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DATA_ROOT, DEVICE, build_batch, load_model, load_oakbase_part_points  # noqa: E402
from smc_engine import RewardContext, smc_generate  # noqa: E402

from dexter.models.probe.grounding_scorer import GroundingScorer  # noqa: E402
from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_ROOT = REPO / "scratch/main"
GT_SANITY_PATH = OUT_ROOT / "phase1_2_gt_sanity.json"
GRADE_A_PATH = OUT_ROOT / "phase1_3_grade_a.json"

K = 16
TEMPERATURE, TOP_K = 4.0, 50
MAX_NEW_TOKENS = 256
CHUNK_SIZE = 8
SEEDS = [0, 1, 2, 3]
DELTA = 0.005
LAM_MINUS, LAM_PLUS, LAM_0 = 5.0, 2.0, 5.0  # "기존 확정 그대로" (phase1_pilot.py)
PRED_THRESH = 0.5

PAIRS = {
    "mug": dict(scene="S10001", category="mug", name="mug_s001",
                target="mug_handle", avoid="mug_body",
                prompt_A="To use a mug, grip the handle with three fingers to lift it efficiently.",
                prompt_C="To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body.",
                reuse_seed0=False),
    "wineglass": dict(scene="C14001", category="wineglass", name="contactpose_wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl",
                       prompt_A="To grasp a wineglass, use three fingers to hold the stem securely.",
                       prompt_C="To grasp a wineglass, use three fingers to hold the stem securely. Avoid touching the bowl.",
                       reuse_seed0=False),
    "flashlight": dict(scene="C23001", category="flashlight", name="contactpose_flashlight",
                        target="flashlight_handle", avoid="bulb_and_reflector",
                        prompt_A="To use a flashlight, grip the handle with four fingers for a secure hold.",
                        prompt_C="To use a flashlight, grip the handle with four fingers for a secure hold. Avoid touching the bulb and reflector.",
                        reuse_seed0=True),
    "trigger_sprayer": dict(scene="s01103", category="trigger_sprayer", name="trigger_sprayer_s103",
                             target="bottle_body", avoid="trigger",
                             prompt_A="To use a trigger sprayer, grip the bottle body with four fingers for a secure hold.",
                             prompt_C="To use a trigger sprayer, grip the bottle body with four fingers for a secure hold. Avoid touching the trigger.",
                             reuse_seed0=True),
    "lotion_pump": dict(scene="s02101", category="lotion_bottle", name="lotion_pump_s101",
                         target="bottle_body", avoid="pump_head",
                         prompt_A="To use a lotion pump, grip the bottle body with four fingers for a secure hold.",
                         prompt_C="To use a lotion pump, grip the bottle body with four fingers for a secure hold. Avoid touching the pump head.",
                         reuse_seed0=True),
}


@torch.no_grad()
def generate_plain(model, preprocess, pc6, prompt, k, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    records = []
    remaining = k
    while remaining > 0:
        b = min(CHUNK_SIZE, remaining)
        pc, ids, mask, vid = build_batch(preprocess, pc6, prompt, K=b)
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            prefill = model._prefill(pc, ids, mask, vid)
            generated_ids = model._generate_tokens(prefill, MAX_NEW_TOKENS, TEMPERATURE, TOP_K,
                                                     constrain_to_actions=True)
            parsed = model._parse_generated(generated_ids, model.config.action_dim, return_cot=True)
        actions = parsed["actions"]
        for i in range(b):
            contacts = {link: np.asarray(v).reshape(-1, 3).tolist() for link, v in parsed["contacts"][i].items()}
            records.append(dict(sample_idx=len(records), seed=seed, prompt=prompt,
                                 contacts=contacts, action=np.asarray(actions[i]).reshape(-1).tolist()))
        del pc, ids, mask
        torch.cuda.empty_cache()
        remaining -= b
    return records


def save_samples(pair, method, seed, records):
    out_dir = OUT_ROOT / pair / method / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples.json").write_text(json.dumps(records))


def already_exists(pair, method, seed):
    return (OUT_ROOT / pair / method / str(seed) / "samples.json").exists()


def get_f_pred_points(scorer, part_pts, avoid_canon, thresh=PRED_THRESH):
    scorer.prepare(part_pts)
    prob = scorer.score(part_pts, avoid_canon).cpu().numpy()
    return part_pts[prob >= thresh]


def main():
    gt_sanity = json.loads(GT_SANITY_PATH.read_text())
    grade_a = json.loads(GRADE_A_PATH.read_text())

    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)
    scorer = GroundingScorer(str(REPO / "checkpoints/grounding_probe_v0"), device=DEVICE)

    diagnostics = {}

    for pair, info in PAIRS.items():
        print(f"\n=== {pair} ===", flush=True)
        tau_obj = (grade_a[pair]["tau_obj_mm"] if pair in grade_a else gt_sanity[pair]["tau_obj_mm"]) / 1000.0

        part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
        P1 = part_pts[part_labels == info["target"]]
        F_gt = part_pts[part_labels == info["avoid"]]

        canon_table = scorer.canonical_table
        avoid_canon = canon_table.get(info["avoid"], {}).get("canonical", info["avoid"])
        F_pred = get_f_pred_points(scorer, part_pts, avoid_canon)
        print(f"  F_gt n={len(F_gt)}  F_pred n={len(F_pred)}  tau_obj={tau_obj*1000:.2f}mm", flush=True)

        ctx_oracle = RewardContext(P1, F_gt, part_pts, DELTA, tau_obj, hand_model, link_local,
                                    LAM_MINUS, LAM_PLUS, LAM_0)
        ctx_pred = RewardContext(P1, F_pred, part_pts, DELTA, tau_obj, hand_model, link_local,
                                  LAM_MINUS, LAM_PLUS, LAM_0)

        xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
        pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)

        pair_diag = []
        for seed in SEEDS:
            # gen_A / gen_C
            for cond, method in [("A", "gen_A"), ("C", "gen_C")]:
                if info["reuse_seed0"] and seed == 0 and already_exists(pair, method, 0):
                    print(f"  [{method} seed{seed}] reused from Phase-2 screening", flush=True)
                    continue
                recs = generate_plain(model, preprocess, pc6, info[f"prompt_{cond}"], K, seed)
                save_samples(pair, method, seed, recs)
                print(f"  [{method} seed{seed}] generated {len(recs)}", flush=True)

            # smc_pred / smc_oracle
            for method, ctx in [("smc_pred", ctx_pred), ("smc_oracle", ctx_oracle)]:
                result = smc_generate(model, preprocess, action_tok, pc6, info["prompt_A"], K, ctx,
                                       seed=seed, temperature=TEMPERATURE, top_k=TOP_K,
                                       max_new_tokens=MAX_NEW_TOKENS, device=DEVICE, use_smc=True)
                records = [
                    dict(sample_idx=i, seed=seed, action=result["actions"][i],
                         contacts=result["contacts"][i], parse_ok=result["parse_ok"][i])
                    for i in range(K)
                ]
                save_samples(pair, method, seed, records)
                pair_diag.append(dict(
                    method=method, seed=seed, selected=result["selected"],
                    n_resample=result["n_resample"], ess_history=result["log"]["ess"],
                    resample_steps=result["log"]["resample_steps"],
                    boundary_steps_count=len(result["log"]["boundary_steps"]),
                    final_logw=result["final_logw"],
                ))
                print(f"  [{method} seed{seed}] SMC done, n_resample={result['n_resample']}, "
                      f"selected={result['selected']}", flush=True)
                torch.cuda.empty_cache()

        diagnostics[pair] = pair_diag

    (OUT_ROOT / "phase3_smc_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print("\nall pairs done. diagnostics -> scratch/main/phase3_smc_diagnostics.json", flush=True)


if __name__ == "__main__":
    main()
