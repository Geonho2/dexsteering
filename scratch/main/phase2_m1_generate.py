"""
Track M / Phase 2 (M-1) — new-pair screening generation.

6 new pairs x {A, C} x K=16, T=4.0, top_k=50, ECoT dummy contact dict, cube
[-0.4,0.4]^3 256 bins (all fixed, model defaults -- not touched here), seed 0
(single global seed, not per-chunk). Saved directly into the Phase-3 main-grid
directory layout (./scratch/main/{pair}/gen_A|gen_C/0/samples.json) so seed-0
screening samples are reused verbatim in Phase 3, no regeneration.

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/main/phase2_m1_generate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "scratch/main/lib"))
from negation_probe import DATA_ROOT, DEVICE, build_batch, load_model  # noqa: E402

K = 16
TEMPERATURE, TOP_K = 4.0, 50
MAX_NEW_TOKENS = 256
CHUNK_SIZE = 8
SEED = 0

PAIRS = {
    "teapot": dict(scene="C13001",
                    prompt_A="To use a teapot, grip the handle with three fingers for a secure hold.",
                    prompt_C="To use a teapot, grip the handle with three fingers for a secure hold. Avoid touching the body."),
    "flashlight": dict(scene="C23001",
                    prompt_A="To use a flashlight, grip the handle with four fingers for a secure hold.",
                    prompt_C="To use a flashlight, grip the handle with four fingers for a secure hold. Avoid touching the bulb and reflector."),
    "hammer": dict(scene="C22001",
                    prompt_A="To use a hammer, grip the handle with four fingers for a secure hold.",
                    prompt_C="To use a hammer, grip the handle with four fingers for a secure hold. Avoid touching the head."),
    "trigger_sprayer": dict(scene="s01103",
                    prompt_A="To use a trigger sprayer, grip the bottle body with four fingers for a secure hold.",
                    prompt_C="To use a trigger sprayer, grip the bottle body with four fingers for a secure hold. Avoid touching the trigger."),
    "cameras": dict(scene="s50125",
                    prompt_A="To use a camera, grip the control panel with four fingers for a secure hold.",
                    prompt_C="To use a camera, grip the control panel with four fingers for a secure hold. Avoid touching the lens."),
    "lotion_pump": dict(scene="s02101",
                    prompt_A="To use a lotion pump, grip the bottle body with four fingers for a secure hold.",
                    prompt_C="To use a lotion pump, grip the bottle body with four fingers for a secure hold. Avoid touching the pump head."),
}


@torch.no_grad()
def generate_with_tokens(model, pc, ids, mask, vision_token_id):
    with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda"), dtype=torch.bfloat16):
        prefill = model._prefill(pc, ids, mask, vision_token_id)
        generated_ids = model._generate_tokens(
            prefill, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, constrain_to_actions=True
        )
        parsed = model._parse_generated(generated_ids, model.config.action_dim, return_cot=True)
    return generated_ids.cpu().numpy(), parsed


def run_pair(model, preprocess, pair_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)

    for cond, dirname in [("A", "gen_A"), ("C", "gen_C")]:
        prompt = info[f"prompt_{cond}"]
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        records = []
        remaining = K
        while remaining > 0:
            b = min(CHUNK_SIZE, remaining)
            pc, ids, mask, vid = build_batch(preprocess, pc6, prompt, K=b)
            token_ids, parsed = generate_with_tokens(model, pc, ids, mask, vid)
            actions = parsed["actions"]
            for i in range(b):
                contacts = {
                    link: np.asarray(v).reshape(-1, 3).tolist()
                    for link, v in parsed["contacts"][i].items()
                }
                records.append(dict(
                    pair=pair_name, scene=info["scene"], condition=cond, prompt=prompt,
                    sample_idx=len(records), seed=SEED,
                    temperature=TEMPERATURE, top_k=TOP_K, max_new_tokens=MAX_NEW_TOKENS,
                    contacts=contacts, action=np.asarray(actions[i]).reshape(-1).tolist(),
                ))
            del pc, ids, mask
            torch.cuda.empty_cache()
            remaining -= b

        out_dir = REPO / "scratch/main" / pair_name / dirname / str(SEED)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "samples.json"
        out_path.write_text(json.dumps(records))
        n_zero = sum(1 for r in records if not r["contacts"])
        acts = np.array([r["action"] for r in records])
        uniq = len(set(tuple(np.round(a, 3)) for a in acts))
        print(f"[{pair_name} {cond}] saved {len(records)} -> {out_path} "
              f"(zero-contact {n_zero}/{K}, unique {uniq}/{K})", flush=True)


if __name__ == "__main__":
    model, preprocess, action_tok, cfg = load_model()
    for pair_name, info in PAIRS.items():
        run_pair(model, preprocess, pair_name, info)
    print("done", flush=True)
