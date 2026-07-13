"""Round 3 Stage D -- visualization.

Panel A: per-pair representative case where the legacy rule (R0: gate->clean
->max min_dF) and the adopted rule (R3a: gate->clean->max Q1) pick a
different particle from the same pool -- 2-panel 3D scatter (selected hand
FK points vs P1/F_delta point cloud) so the rule-change effect on selection
is visible, not just numeric.

Panel B: P0 (legacy potential, round2 smc_pred) vs the adopted potential
(P1_lam2, round3 pilot) -- same style comparison for the SMC-selected
particle on a representative seed per pair, both selected with R3a+T1 (the
adopted recipe) so the panel isolates the potential's effect.

Usage: python scratch/main/round3/stage_d_viz.py
(CPU/light-GPU: FK only, no model)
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
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"
VIZ = ROUND3 / "viz"
VIZ.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROUND2 / "diag"))
from metrics_lib import PAIRS, compute_metrics, fk_all, load_pair_geometry  # noqa: E402

GT_METRICS_R2 = json.loads((ROUND3 / "gt_metrics.json").read_text())
SCORES_R2 = json.loads((ROUND3 / "analytic_scores.json").read_text())
GT_METRICS_C = json.loads((ROUND3 / "gt_metrics_stage_c.json").read_text())
SCORES_C = json.loads((ROUND3 / "analytic_scores_stage_c.json").read_text())
GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())

SEEDS8 = [str(s) for s in range(8)]
N_GATE_THRESH = 3


def merged(gt_src, sc_src, pair, method, seeds):
    gt_by_seed = gt_src.get(pair, {}).get(method, {})
    sc_by_seed = sc_src.get(pair, {}).get(method, {})
    out = {}
    for seed in seeds:
        gt_list = gt_by_seed.get(seed)
        sc_list = sc_by_seed.get(seed)
        if gt_list is None or sc_list is None:
            continue
        sc_by_idx = {d["sample_idx"]: d for d in sc_list}
        merged_list = []
        for gt in gt_list:
            sc = sc_by_idx.get(gt["sample_idx"])
            if sc is None or gt.get("sim") is None:
                continue
            m = dict(gt)
            m["Q1"] = sc["Q1"]
            m["pen"] = sc["pen"]
            merged_list.append(m)
        if merged_list:
            out[seed] = merged_list
    return out


def select_r0(m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF"])
    clean = [i for i in gate_ok if not m[i]["violation"]]
    pool = clean if clean else gate_ok
    return max(pool, key=lambda i: m[i]["min_dF"])


def select_r3a_t1(m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF_pred"])
    clean = [i for i in gate_ok if m[i]["min_dF_pred"] >= 0.010]
    pool = clean if clean else gate_ok
    return max(pool, key=lambda i: m[i]["Q1"])


def plot_scene(ax, fk, part_pts, P1_mask, Fdelta_mask, title):
    other_mask = ~(P1_mask | Fdelta_mask)
    ax.scatter(*part_pts[other_mask].T, s=1, c="lightgray", alpha=0.3)
    ax.scatter(*part_pts[P1_mask].T, s=2, c="tab:blue", alpha=0.6)
    ax.scatter(*part_pts[Fdelta_mask].T, s=2, c="tab:red", alpha=0.6)
    for pts in fk.values():
        ax.scatter(*pts[0].T, s=3, c="black", alpha=0.5)
    ax.set_title(title, fontsize=9)
    ax.view_init(elev=20, azim=60)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def render_2panel(actions, idx_a, idx_b, label_a, label_b, geom, out_path, suptitle):
    part_pts = geom["part_pts"]
    p1_tree, fd_tree = cKDTree(geom["P1"]), cKDTree(geom["F_delta"])
    P1_mask = p1_tree.query(part_pts)[0] < 1e-9
    Fdelta_mask = fd_tree.query(part_pts)[0] < 1e-9
    fig = plt.figure(figsize=(9, 3))
    for j, (idx, label) in enumerate([(idx_a, label_a), (idx_b, label_b)]):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        fk = fk_all(actions[idx:idx + 1])
        plot_scene(ax, fk, part_pts, P1_mask, Fdelta_mask, label)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def load_samples(root, pair, method, seed):
    sp = root / pair / method / str(seed) / "samples.json"
    return json.loads(sp.read_text()) if sp.exists() else None


def panel_a_rule_change():
    """R0 vs R3a+T1 on the same pool (round2 smc_pred, seeds 0-7)."""
    sections = []
    for pair in PAIRS:
        geom = load_pair_geometry(pair)
        pool = merged(GT_METRICS_R2, SCORES_R2, pair, "smc_pred", SEEDS8)
        found = None
        for seed, m in pool.items():
            i0, i3 = select_r0(m), select_r3a_t1(m)
            if i0 != i3:
                found = (seed, m, i0, i3)
                break
        if found is None:
            sections.append(f"<section><h2>{pair}</h2><p>R0/R3a+T1 select the same particle on every seed 0-7.</p></section>")
            continue
        seed, m, i0, i3 = found
        samples = load_samples(ROUND2, pair, "smc_pred", seed)
        actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
        png = VIZ / f"{pair}_R0_vs_R3a.png"
        render_2panel(actions, i0, i3,
                      f"R0 (idx {i0}) min_dF={m[i0]['min_dF']*1000:.1f}mm",
                      f"R3a+T1 (idx {i3}) Q1={m[i3]['Q1']:.3f}",
                      geom, png, f"{pair} / smc_pred / seed{seed} -- rule change")
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        sections.append(f'''<section><h2>{pair}</h2>
<p>pool=smc_pred seed={seed} -- avoid: R0={m[i0]["avoid"]} R3a={m[i3]["avoid"]} | sim: R0={m[i0]["sim"]} R3a={m[i3]["sim"]}</p>
<img src="data:image/png;base64,{b64}" style="max-width:100%"></section>''')
    return sections


def panel_b_potential_change():
    """P0(legacy, round2 smc_pred) vs P1_lam2(adopted, round3 pilot), both
    selected with R3a+T1, representative seed = first seed where the two
    pools pick particles with different CSR outcome."""
    sections = []
    for pair in PAIRS:
        geom = load_pair_geometry(pair)
        pool_p0 = merged(GT_METRICS_R2, SCORES_R2, pair, "smc_pred", SEEDS8)
        pool_p1 = merged(GT_METRICS_C, SCORES_C, pair, "smc_pred_P1_lam2", SEEDS8)
        found = None
        for seed in SEEDS8:
            if seed not in pool_p0 or seed not in pool_p1:
                continue
            m0, m1 = pool_p0[seed], pool_p1[seed]
            i0, i1 = select_r3a_t1(m0), select_r3a_t1(m1)
            csr0 = bool(m0[i0]["avoid"] and m0[i0]["sim"])
            csr1 = bool(m1[i1]["avoid"] and m1[i1]["sim"])
            if csr0 != csr1:
                found = (seed, m0, m1, i0, i1, csr0, csr1)
                break
        if found is None:
            seed = SEEDS8[0]
            m0, m1 = pool_p0.get(seed), pool_p1.get(seed)
            if m0 is None or m1 is None:
                sections.append(f"<section><h2>{pair}</h2><p>insufficient data.</p></section>")
                continue
            i0, i1 = select_r3a_t1(m0), select_r3a_t1(m1)
            csr0 = bool(m0[i0]["avoid"] and m0[i0]["sim"])
            csr1 = bool(m1[i1]["avoid"] and m1[i1]["sim"])
        else:
            seed, m0, m1, i0, i1, csr0, csr1 = found

        samples0 = load_samples(ROUND2, pair, "smc_pred", seed)
        samples1 = load_samples(ROUND3, pair, "smc_pred_P1_lam2", seed)
        actions0 = np.array([s["action"] for s in samples0], dtype=np.float32)[:, :28]
        actions1 = np.array([s["action"] for s in samples1], dtype=np.float32)[:, :28]

        part_pts = geom["part_pts"]
        p1_tree, fd_tree = cKDTree(geom["P1"]), cKDTree(geom["F_delta"])
        P1_mask = p1_tree.query(part_pts)[0] < 1e-9
        Fdelta_mask = fd_tree.query(part_pts)[0] < 1e-9
        fig = plt.figure(figsize=(9, 3))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        plot_scene(ax, fk_all(actions0[i0:i0 + 1]), part_pts, P1_mask, Fdelta_mask,
                   f"P0 legacy (idx {i0}) CSR={csr0}")
        ax = fig.add_subplot(1, 2, 2, projection="3d")
        plot_scene(ax, fk_all(actions1[i1:i1 + 1]), part_pts, P1_mask, Fdelta_mask,
                   f"P1_lam2 adopted (idx {i1}) CSR={csr1}")
        fig.suptitle(f"{pair} / seed{seed} -- potential change (both R3a+T1 selected)", fontsize=10)
        fig.tight_layout()
        png = VIZ / f"{pair}_P0_vs_P1lam2.png"
        fig.savefig(png, dpi=110)
        plt.close(fig)
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        sections.append(f'''<section><h2>{pair}</h2>
<p>seed={seed} -- CSR: P0={csr0}  P1_lam2={csr1}</p>
<img src="data:image/png;base64,{b64}" style="max-width:100%"></section>''')
    return sections


def main():
    sec_a = panel_a_rule_change()
    sec_b = panel_b_potential_change()
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Round3 Stage D viz</title>
<style>body{{font-family:sans-serif;background:#111;color:#eee;margin:2rem}}
img{{background:#fff}}</style></head><body>
<h1>Panel A -- R0 (legacy) vs R3a+T1 (adopted) selection, same pool</h1>
{"".join(sec_a)}
<h1>Panel B -- P0 (legacy potential) vs P1_lam2 (adopted potential), both R3a+T1-selected</h1>
{"".join(sec_b)}
</body></html>"""
    (VIZ / "index.html").write_text(html)
    print(f"saved -> {VIZ / 'index.html'}")


if __name__ == "__main__":
    main()
