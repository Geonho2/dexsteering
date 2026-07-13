"""Round 4 Phase 4 viz -- self-contained HTML (PNG base64).
A consistency histogram, B miss-rate crosstab heatmaps, D budget curve,
E 1-2 main-table BoN-A(R3a+T1) selected-particle 3D cases (GPU-guarded).
Metric-eye mismatch -> METRIC_EYE_MISMATCH.md.

Usage: CUDA_VISIBLE_DEVICES=<healthy gpu> python scratch/main/round4/phase4_viz.py
"""
import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"
ROUND3P5 = REPO / "scratch/main/round3p5"
R4 = REPO / "scratch/main/round4"
VIZ = R4 / "viz"
VIZ.mkdir(parents=True, exist_ok=True)

CONS = json.loads((R4 / "analysis_consistency.json").read_text())
BCD = json.loads((R4 / "analysis_bcd.json").read_text())
MT4 = json.loads((R4 / "main_table_v4.json").read_text())


def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode("ascii")


def hist_plot():
    h = CONS["histogram"]
    counts, edges = np.array(h["counts"]), np.array(h["edges"])
    centers = (edges[:-1] + edges[1:]) / 2 * 1000
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(centers, counts, width=(centers[1] - centers[0]) * 0.9, color="tab:purple", alpha=0.8)
    ax.axvline(10, color="red", ls="--", lw=1, label="1cm")
    o = CONS["overall"]
    ax.set_xlabel("contact-action gap  max_i d(p_i, FK_{l_i})  [mm]")
    ax.set_ylabel("particles")
    ax.set_title(f"Contact-action inconsistency (gen_A pool, n={o['n']}): "
                 f"mean {o['consistency_mean']*1000:.0f}mm, {o['frac_gt_1cm']*100:.0f}% >1cm")
    ax.legend(fontsize=8); fig.tight_layout()
    out = VIZ / "A_consistency.png"; fig.savefig(out, dpi=110); plt.close(fig)
    return out


def crosstab_plot():
    b = BCD["B_miss_rate_crosstab"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (name, v) in zip(axes, b.items()):
        ct = v["crosstab"]
        M = np.array([[ct["pen0_viol0"], ct["pen0_viol1"]], [ct["pen1_viol0"], ct["pen1_viol1"]]])
        ax.imshow(M, cmap="Oranges")
        for (r, c), val in np.ndenumerate(M):
            ax.text(c, r, str(val), ha="center", va="center", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["clean", "violated"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["no penalty", "penalty"], fontsize=8)
        ax.set_title(f"{name}\nmiss rate={v['miss_rate']:.3f}", fontsize=9)
    fig.suptitle("miss rate = P(violated | no token-level penalty flag), uniform d_F>10mm event", fontsize=10)
    fig.tight_layout()
    out = VIZ / "B_crosstab.png"; fig.savefig(out, dpi=110); plt.close(fig)
    return out


def budget_plot():
    ks = [2, 4, 8, 16, 32]
    row = BCD["D_budget_curve"]["bon_at_k_4pair"]
    vals = [row["BoN@2"], row["BoN@4"], row["BoN@8"], row["BoN@16"], row["BoN@32(pseudo)"]]
    smc = BCD["D_budget_curve"]["smc_star_csr_4pair"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(ks, vals, "-o", label="BoN@k (4-pair avg, R3a+T1)")
    if smc:
        ax.axhline(smc, ls="--", color="tab:green", label=f"SMC(S*)@16 = {smc:.3f} (~BoN@2)")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("BoN budget k (log2)"); ax.set_ylabel("CSR")
    ax.set_title("Budget curve: SMC@16 buys only ~BoN@2; BoN saturates by k=8")
    ax.legend(fontsize=8); fig.tight_layout()
    out = VIZ / "D_budget.png"; fig.savefig(out, dpi=110); plt.close(fig)
    return out


def case_3d():
    """GPU-guarded BoN-A(R3a+T1) selected-particle 3D for wineglass+trigger_sprayer."""
    try:
        sys.path.insert(0, str(ROUND2 / "diag"))
        from metrics_lib import load_pair_geometry, fk_all
        from scipy.spatial import cKDTree
        GT = json.loads((ROUND3 / "gt_metrics.json").read_text())
        SC = json.loads((ROUND3 / "analytic_scores.json").read_text())
        N_GATE, T1 = 3, 0.010
        secs, mismatches = [], []
        for pair in ["wineglass", "trigger_sprayer"]:
            geom = load_pair_geometry(pair)
            # pick seed 0's selected particle
            seed = "0"
            gl = GT[pair]["gen_A"][seed]; sl = {d["sample_idx"]: d for d in SC[pair]["gen_A"][seed]}
            m = [dict(g, Q1=sl[g["sample_idx"]]["Q1"]) for g in gl if g.get("sim") is not None]
            gate = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE]
            clean = [i for i in gate if m[i]["min_dF_pred"] >= T1] if gate else []
            idx = max(clean or gate or range(len(m)), key=lambda i: m[i].get("Q1", -1) if (clean or gate) else m[i]["min_dF_pred"])
            samples = json.loads((ROUND2 / pair / "gen_A" / seed / "samples.json").read_text())
            acts = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
            part_pts = geom["part_pts"]
            P1m = cKDTree(geom["P1"]).query(part_pts)[0] < 1e-9
            Fdm = cKDTree(geom["F_delta"]).query(part_pts)[0] < 1e-9
            fk = fk_all(acts[idx:idx + 1])
            fig = plt.figure(figsize=(4.5, 3.5)); ax = fig.add_subplot(111, projection="3d")
            ax.scatter(*part_pts[~(P1m | Fdm)].T, s=1, c="lightgray", alpha=0.3)
            ax.scatter(*part_pts[P1m].T, s=2, c="tab:blue", alpha=0.6)
            ax.scatter(*part_pts[Fdm].T, s=2, c="tab:red", alpha=0.6)
            for pts in fk.values():
                ax.scatter(*pts[0].T, s=3, c="black", alpha=0.5)
            ax.set_title(f"{pair} BoN-A(R3a+T1) sel idx{idx}\nCSR={int(bool(m[idx]['avoid'] and m[idx]['sim']))}", fontsize=9)
            ax.view_init(elev=20, azim=60); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            fig.tight_layout(); out = VIZ / f"E_{pair}.png"; fig.savefig(out, dpi=110); plt.close(fig)
            secs.append(f"<section><h3>{pair}</h3><img src='data:image/png;base64,{b64(out)}' style='max-width:100%'></section>")
        return secs, mismatches
    except Exception as e:
        return [f"<p>3D case skipped: {e}</p>"], []


def main():
    imgs = [("A — contact-action inconsistency", hist_plot()),
            ("B — miss-rate crosstab (token-proxy predictive limit)", crosstab_plot()),
            ("D — budget curve", budget_plot())]
    secs = [f"<section><h2>{t}</h2><img src='data:image/png;base64,{b64(p)}' style='max-width:100%'></section>" for t, p in imgs]
    case_secs, mismatches = case_3d()
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Round4 analysis</title>
<style>body{{font-family:sans-serif;background:#111;color:#eee;margin:2rem}} img{{background:#fff}}</style></head><body>
<h1>Round 4 — 분석 섹션 자료</h1>
<p>headline: [decompose → BoN-A(k=16) → R3a+T1]. SMC 계열은 분석 섹션(A/B/C/D)으로 재조준(round3p6 D2/D5).</p>
{"".join(secs)}
<h2>E — BoN-A(R3a+T1) 선택 particle 대표 케이스 (P1=파랑/F_delta=빨강/손 FK=검정)</h2>
{"".join(case_secs)}
</body></html>"""
    (VIZ / "index.html").write_text(html)
    if mismatches:
        (R4 / "METRIC_EYE_MISMATCH.md").write_text("\n".join(mismatches))
    print(f"saved -> {VIZ/'index.html'}")


if __name__ == "__main__":
    main()
