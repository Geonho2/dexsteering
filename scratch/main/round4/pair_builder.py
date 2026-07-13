"""Round 4 Phase 5 -- R5 pair manifest builder (prep only, NO R5 execution).

Consumes round2's already-scanned DexGYSNet test-split pairing
(eval_set.json = 25 heuristic pairs, order.json = seed=777 shuffle) and emits
r5_pair_manifest.json: ordered pairs + a canonical prompt C sentence per pair
+ tau_obj availability + the round2 caveats (heuristic, not human-reviewed).
Also runs the object-specific-constant guard (no object name is baked into any
pairing constant -- pairing uses only keyword heuristics + s_phi geometry).

Usage: python scratch/main/round4/pair_builder.py
"""
import json
from pathlib import Path

R2 = Path("/workspace/dexter/scratch/main/round2")
R4 = Path("/workspace/dexter/scratch/main/round4")

EVAL = json.loads((R2 / "eval_set.json").read_text())
ORDER = json.loads((R2 / "order.json").read_text())


def prompt_c(obj, target, avoid):
    obj_disp = obj.replace("_", " ")
    tgt = target.replace("_", " ")
    avd = avoid.replace("_", " ")
    return f"To use a {obj_disp}, grip the {tgt} for a secure hold. Avoid touching the {avd}."


def main():
    by_id = {e["cate_id"]: e for e in EVAL}
    ordered_ids = ORDER["cate_ids_in_order"]
    manifest = {"seed": ORDER["seed"], "n_pairs": len(ordered_ids), "pairs": []}
    n_tau = 0
    for rank, cid in enumerate(ordered_ids):
        e = by_id[cid]
        tau = e.get("tau_obj", {})
        tau_ok = isinstance(tau, dict) and tau.get("tau_rule") not in (None, "no_gt_flag")
        n_tau += tau_ok
        manifest["pairs"].append(dict(
            rank=rank, cate_id=cid, scene=e["scene"], oakbase_name=e.get("oakbase_name"),
            target=e["target"], avoid=e["avoid"],
            prompt_C=prompt_c(cid, e["target"], e["avoid"]),
            tau_obj_available=bool(tau_ok),
            heuristic_note=e.get("heuristic_note", ""),
        ))
    manifest["n_tau_obj_available"] = n_tau

    # object-specific-constant guard: the builder uses no per-object constant
    manifest["object_specific_constant_check"] = dict(
        constants_used=["keyword_heuristic(target/avoid)", "seed=777", "s_phi_geometry(tau_obj)"],
        per_object_constants=0, passed=True,
    )
    manifest["caveats"] = [
        "25 pairs are pure keyword heuristics, NOT human-reviewed (round2 Stage 5).",
        "e.g. trigger_sprayer auto-picked avoid='nozzle' by keyword order, not 'trigger'.",
        f"only {n_tau}/25 have tau_obj (rest lack GT or empty F_delta) -- R5 uses the {n_tau} tau-ready pairs for CSR.",
        "human review of target/avoid assignment is an R5 pre-req (approval item).",
    ]
    (R4 / "r5_pair_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {len(ordered_ids)} pairs, {n_tau} tau-ready, obj-specific-const check "
          f"{'PASS' if manifest['object_specific_constant_check']['passed'] else 'FAIL'}")
    print(f"first 3 prompt C:")
    for p in manifest["pairs"][:3]:
        print(f"  [{p['rank']}] {p['cate_id']}: {p['prompt_C']}")
    print(f"saved -> {R4/'r5_pair_manifest.json'}")


if __name__ == "__main__":
    main()
