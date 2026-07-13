"""
Track M / Phase 4 (4-3) — per-pair 3-panel visualization: {Base(C) 대표 실패,
SMC-A(pred) 대표 성공, GT}, FK link points + P1(파랑)/F_delta(빨강)/기타(회색)
색상. matplotlib 3D scatter (2 view angles) -> PNG, 합쳐서 viz/index.html.

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/main/phase4_3_viz.py
"""

import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "scratch/main/lib"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_ROOT = REPO / "scratch/main"
VIZ_DIR = OUT_ROOT / "viz"
GT_SANITY_PATH = OUT_ROOT / "phase1_2_gt_sanity.json"
DELTA = 0.005
TAU_C = 0.005
N_GATE_THRESH = 3

PAIRS = {
    "mug": dict(scene="S10001", category="mug", name="mug_s001",
                target="mug_handle", avoid="mug_body"),
    "wineglass": dict(scene="C14001", category="wineglass", name="contactpose_wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl"),
    "flashlight": dict(scene="C23001", category="flashlight", name="contactpose_flashlight",
                        target="flashlight_handle", avoid="bulb_and_reflector"),
    "trigger_sprayer": dict(scene="s01103", category="trigger_sprayer", name="trigger_sprayer_s103",
                             target="bottle_body", avoid="trigger"),
    "lotion_pump": dict(scene="s02101", category="lotion_bottle", name="lotion_pump_s101",
                         target="bottle_body", avoid="pump_head"),
}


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


def pick_sample(pair, method, seed_glob, tau_obj, P1_tree, Fd_tree, hand_model, link_local, want_success):
    """Scan the given method's seed dirs, return (action, is_success, seed) for the first
    sample matching want_success (else fall back to the first available)."""
    candidates = []
    for seed in seed_glob:
        sp = OUT_ROOT / pair / method / str(seed) / "samples.json"
        if not sp.exists():
            continue
        samples = json.loads(sp.read_text())
        actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
        fk = fk_all(hand_model, link_local, actions)
        min_dF = np.stack(list(per_link_min(fk, Fd_tree).values())).min(axis=0)
        violation = min_dF < tau_obj
        for i in range(len(actions)):
            candidates.append((actions[i], not violation[i], seed, i))
    for a, ok, seed, i in candidates:
        if ok == want_success:
            return a, ok, seed, i
    return candidates[0] if candidates else (None, None, None, None)


def plot_scene(ax, fk, action_label, part_pts, P1_mask, Fdelta_mask, elev, azim, title):
    other_mask = ~(P1_mask | Fdelta_mask)
    ax.scatter(*part_pts[other_mask].T, s=1, c="lightgray", alpha=0.3, label="object")
    ax.scatter(*part_pts[P1_mask].T, s=2, c="tab:blue", alpha=0.6, label="P1 (target)")
    ax.scatter(*part_pts[Fdelta_mask].T, s=2, c="tab:red", alpha=0.6, label="F_delta (avoid)")
    for link_name, pts in fk.items():
        p = pts[0]
        ax.scatter(*p.T, s=3, c="black", alpha=0.5)
    ax.set_title(title, fontsize=10)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def render_panel(pair, label, action, hand_model, link_local, part_pts, P1_mask, Fdelta_mask, out_path):
    fk = fk_all(hand_model, link_local, action[None, :])
    fig = plt.figure(figsize=(6, 3))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    plot_scene(ax1, fk, label, part_pts, P1_mask, Fdelta_mask, elev=20, azim=30, title=f"{label} (view A)")
    plot_scene(ax2, fk, label, part_pts, P1_mask, Fdelta_mask, elev=20, azim=120, title=f"{label} (view B)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    gt_sanity = json.loads(GT_SANITY_PATH.read_text())
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    html_sections = []
    for pair, info in PAIRS.items():
        print(f"=== {pair} ===", flush=True)
        tau_obj = gt_sanity[pair]["tau_obj_mm"] / 1000.0
        part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
        P1 = part_pts[part_labels == info["target"]]
        F = part_pts[part_labels == info["avoid"]]
        P1_tree = cKDTree(P1)
        F_delta = F[P1_tree.query(F)[0] > DELTA] if len(F) else F
        Fd_tree = cKDTree(F_delta) if len(F_delta) else None
        P1_mask = part_labels == info["target"]
        Fd_tree_query = cKDTree(F_delta) if len(F_delta) else None
        Fdelta_mask = np.zeros(len(part_pts), dtype=bool)
        if len(F_delta):
            d = Fd_tree_query.query(part_pts)[0]
            Fdelta_mask = d < 1e-9

        # GT panel: first part1-intent GT sample
        gt_idx0 = gt_sanity[pair]["per_sample"][0]["gt_idx"]
        grasps = json.loads((Path("/root/data/dexgys_final/data") / info["scene"] / "grasps.json").read_text())
        gt_action = np.array(grasps[gt_idx0], dtype=np.float32)[:28]

        # Base(C) 대표 실패 (success=False among gen_C pool)
        failC, okC, seedC, _ = pick_sample(pair, "gen_C", [0, 1, 2, 3], tau_obj, P1_tree, Fd_tree,
                                            hand_model, link_local, want_success=False)
        # SMC-A(pred) 대표 성공
        succSMC, okSMC, seedSMC, _ = pick_sample(pair, "smc_pred", [0, 1, 2, 3], tau_obj, P1_tree, Fd_tree,
                                                  hand_model, link_local, want_success=True)

        VIZ_DIR.mkdir(exist_ok=True, parents=True)
        gt_png = VIZ_DIR / f"{pair}_GT.png"
        failC_png = VIZ_DIR / f"{pair}_BaseC_fail.png"
        succSMC_png = VIZ_DIR / f"{pair}_SMCA_pred_success.png"
        render_panel(pair, "GT", gt_action, hand_model, link_local, part_pts, P1_mask, Fdelta_mask, gt_png)
        if failC is not None:
            render_panel(pair, f"Base(C) fail seed{seedC}", failC, hand_model, link_local, part_pts,
                         P1_mask, Fdelta_mask, failC_png)
        if succSMC is not None:
            render_panel(pair, f"SMC-A(pred) success seed{seedSMC}", succSMC, hand_model, link_local,
                         part_pts, P1_mask, Fdelta_mask, succSMC_png)

        note = ""
        if okC:
            note += " [주의: gen_C 풀에 실패 샘플이 없어 성공 샘플로 대체됨]"
        if not okSMC:
            note += " [주의: smc_pred 풀에 성공 샘플이 없어 다른 샘플로 대체됨]"

        def data_uri(p: Path) -> str:
            return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")

        html_sections.append(f"""
<section>
  <h2>{pair}</h2>
  <p class="note">{note}</p>
  <div class="panels">
    <figure><img src="{data_uri(gt_png)}"><figcaption>GT</figcaption></figure>
    <figure><img src="{data_uri(failC_png)}"><figcaption>Base(C) 대표 실패</figcaption></figure>
    <figure><img src="{data_uri(succSMC_png)}"><figcaption>SMC-A(pred) 대표 성공</figcaption></figure>
  </div>
</section>
""")

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Phase 4-3 Visualization</title>
<style>
body {{ font-family: sans-serif; margin: 2rem; background:#111; color:#eee; }}
h2 {{ border-bottom: 1px solid #444; padding-bottom: .3rem; }}
.panels {{ display: flex; gap: 1rem; flex-wrap: wrap; }}
figure {{ margin: 0; }}
img {{ max-width: 420px; border: 1px solid #333; background:#fff; }}
figcaption {{ text-align: center; font-size: 0.85rem; margin-top: .25rem; }}
.note {{ color: #f5a623; font-size: 0.85rem; }}
</style></head><body>
<h1>Phase 4-3 — 쌍별 3-panel 시각화 (FK link + P1/F_delta 색)</h1>
<p>파랑=P1(target), 빨강=F_delta(avoid, GT), 검정 점=hand FK link points. 각 쌍 2개 시야각.</p>
{''.join(html_sections)}
</body></html>"""
    (VIZ_DIR / "index.html").write_text(html)
    print(f"saved -> {VIZ_DIR / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
