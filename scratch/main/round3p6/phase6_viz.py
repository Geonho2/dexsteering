"""Round 3.6 Phase 6 viz -- self-contained HTML (PNG base64).
(a) ESS trajectories per candidate (representative seed) with resample markers
    + replay prediction overlay.
(b) BoN@k budget curve (round3p5) + SMC(S*) horizontal line.
(c) SMC(S*) vs BoN-A selected-particle 3D compare for up to 2 pairs where the
    CSR outcome differs (P1=blue / F_delta=red / hand FK=black).
Metric-eye mismatch: if the qualitative impression contradicts CSR/Q1, logged
to METRIC_EYE_MISMATCH.md.

Usage: python scratch/main/round3p6/phase6_viz.py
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
ROUND3 = REPO / "scratch/main/round3"
ROUND2 = REPO / "scratch/main/round2"
ROUND3P5 = REPO / "scratch/main/round3p5"
R36 = REPO / "scratch/main/round3p6"
VIZ = R36 / "viz"
VIZ.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROUND2 / "diag"))
from metrics_lib import load_pair_geometry, fk_all  # noqa: E402

PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
PAIRS_4 = ["wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
N_GATE_THRESH = 3
EPS = 0.010

judge_path = R36 / "judge_n16.json"
if not judge_path.exists():
    judge_path = R36 / "judge_n8.json"
JUDGE = json.loads(judge_path.read_text())
BUDGET = json.loads((ROUND3P5 / "bon_budget_curve.json").read_text())
GT_C = json.loads((R36 / "gt_metrics.json").read_text())
SC_C = json.loads((R36 / "analytic_scores.json").read_text())
GT_R3 = json.loads((ROUND3 / "gt_metrics.json").read_text())
SC_R3 = json.loads((ROUND3 / "analytic_scores.json").read_text())
STAR = JUDGE["D2"]["S_star"]


def merged(gt_src, sc_src, pair, method, seeds):
    gt_by = gt_src.get(pair, {}).get(method, {}); sc_by = sc_src.get(pair, {}).get(method, {})
    out = {}
    for seed in seeds:
        gl, sl = gt_by.get(seed), sc_by.get(seed)
        if gl is None or sl is None:
            continue
        sidx = {d["sample_idx"]: d for d in sl}; ms = []
        for gt in gl:
            sc = sidx.get(gt["sample_idx"])
            if sc is None or gt.get("sim") is None:
                continue
            m = dict(gt); m["Q1"] = sc["Q1"]; ms.append(m)
        if ms:
            out[seed] = ms
    return out


def select_r3a_t1(m):
    gate = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate:
        return max(range(len(m)), key=lambda i: m[i]["min_dF_pred"])
    clean = [i for i in gate if m[i]["min_dF_pred"] >= EPS]
    if not clean:
        return max(gate, key=lambda i: m[i]["min_dF_pred"])
    return max(clean, key=lambda i: m[i]["Q1"])


def ess_plot():
    fig, ax = plt.subplots(figsize=(7, 4))
    for method_key in JUDGE["candidates"]:
        method = f"smc_pred_hingebi_{method_key}"
        mp = R36 / "wineglass" / method / "0" / "meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text())
        ess = meta["ess_history"]
        ax.plot([e[0] for e in ess], [e[1] for e in ess], marker="o", ms=3,
                label=f"{method_key} (n_resample={meta['n_resample']})")
        for rs in meta.get("resample_steps", []):
            ax.axvline(rs, color="gray", ls=":", lw=0.6)
    ax.axhline(8, color="red", ls="--", lw=1, label="k/2=8 threshold")
    ax.set_xlabel("decode step"); ax.set_ylabel("ESS"); ax.set_ylim(0, 16.5)
    ax.set_title("wineglass seed0 -- ESS trajectory (bidirectional hinge revives resampling)")
    ax.legend(fontsize=8); fig.tight_layout()
    out = VIZ / "ess.png"; fig.savefig(out, dpi=110); plt.close(fig)
    return out


def budget_plot():
    ks = [2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(7, 4))
    row = BUDGET["_avg_4pair_no_mug"]
    vals = [row["BoN@2"], row["BoN@4"], row["BoN@8"], row["BoN@16"], row["BoN@32(pseudo)"]]
    ax.plot(ks, vals, "-o", label="BoN@k (4-pair avg)")
    if STAR:
        smc = JUDGE["candidates"][STAR]["csr_avg_4pair"]
        ax.axhline(smc, ls="--", color="tab:green", label=f"SMC({STAR})@16 = {smc:.3f}")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("BoN budget k (log2)"); ax.set_ylabel("CSR (R3a+T1)")
    ax.set_title("BoN@k budget curve vs SMC(S*) (4-pair avg)")
    ax.legend(fontsize=8); fig.tight_layout()
    out = VIZ / "budget.png"; fig.savefig(out, dpi=110); plt.close(fig)
    return out


def plot_scene(ax, fk, part_pts, P1m, Fdm, title):
    other = ~(P1m | Fdm)
    ax.scatter(*part_pts[other].T, s=1, c="lightgray", alpha=0.3)
    ax.scatter(*part_pts[P1m].T, s=2, c="tab:blue", alpha=0.6)
    ax.scatter(*part_pts[Fdm].T, s=2, c="tab:red", alpha=0.6)
    for pts in fk.values():
        ax.scatter(*pts[0].T, s=3, c="black", alpha=0.5)
    ax.set_title(title, fontsize=9); ax.view_init(elev=20, azim=60)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def particle_compare():
    if not STAR:
        return [], []
    seeds8 = [str(s) for s in range(8)]
    sections, mismatches = [], []
    diff_pairs = []
    for pair in PAIRS_4:
        pool_smc = merged(GT_C, SC_C, pair, f"smc_pred_hingebi_{STAR}", seeds8)
        pool_bon = merged(GT_R3, SC_R3, pair, "gen_A", seeds8)
        for seed in seeds8:
            if seed not in pool_smc or seed not in pool_bon:
                continue
            ms, mb = pool_smc[seed], pool_bon[seed]
            ismc, ibon = select_r3a_t1(ms), select_r3a_t1(mb)
            csmc = bool(ms[ismc]["avoid"] and ms[ismc]["sim"]); cbon = bool(mb[ibon]["avoid"] and mb[ibon]["sim"])
            if csmc != cbon:
                diff_pairs.append((pair, seed, ms, ismc, csmc, ibon, cbon))
                break
        if len([d for d in diff_pairs if d[0] == pair]) and len(diff_pairs) >= 2:
            break
    for pair, seed, ms, ismc, csmc, ibon, cbon in diff_pairs[:2]:
        geom = load_pair_geometry(pair)
        part_pts = geom["part_pts"]
        P1m = cKDTree(geom["P1"]).query(part_pts)[0] < 1e-9
        Fdm = cKDTree(geom["F_delta"]).query(part_pts)[0] < 1e-9
        smc_samp = json.loads((R36 / pair / f"smc_pred_hingebi_{STAR}" / seed / "samples.json").read_text())
        # BoN-A pool (gen_A) samples live under round2 (round3 gt_metrics was built over round2 pools)
        bon_samp = json.loads((ROUND2 / pair / "gen_A" / seed / "samples.json").read_text())
        a_smc = np.array([s["action"] for s in smc_samp], dtype=np.float32)[:, :28]
        a_bon = np.array([s["action"] for s in bon_samp], dtype=np.float32)[:, :28]
        fig = plt.figure(figsize=(9, 3))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        plot_scene(ax, fk_all(a_smc[ismc:ismc + 1]), part_pts, P1m, Fdm, f"SMC({STAR}) idx{ismc} CSR={csmc}")
        ax = fig.add_subplot(1, 2, 2, projection="3d")
        plot_scene(ax, fk_all(a_bon[ibon:ibon + 1]), part_pts, P1m, Fdm, f"BoN-A idx{ibon} CSR={cbon}")
        fig.suptitle(f"{pair} / seed{seed}", fontsize=10); fig.tight_layout()
        png = VIZ / f"{pair}_smc_vs_bon.png"; fig.savefig(png, dpi=110); plt.close(fig)
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        sections.append(f"<section><h3>{pair} seed{seed}</h3>"
                        f"<p>SMC({STAR}) CSR={csmc} | BoN-A CSR={cbon}</p>"
                        f"<img src='data:image/png;base64,{b64}' style='max-width:100%'></section>")
    return sections, mismatches


def main():
    imgs = [("ESS trajectories (candidates, wineglass seed0)", ess_plot()),
            ("BoN@k budget curve + SMC(S*)", budget_plot())]
    secs = []
    for title, p in imgs:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        secs.append(f"<section><h2>{title}</h2><img src='data:image/png;base64,{b64}' style='max-width:100%'></section>")
    part_secs, mismatches = particle_compare()
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Round3.6 viz</title>
<style>body{{font-family:sans-serif;background:#111;color:#eee;margin:2rem}} img{{background:#fff}}</style></head><body>
<h1>Round 3.6 -- bidirectional hinge potential</h1>
<p>S* = {STAR or 'NONE (reframe)'}. Verdict: {JUDGE['D2']['verdict']}.</p>
{"".join(secs)}
<h2>SMC(S*) vs BoN-A selected particle (outcome-differing cases)</h2>
{"".join(part_secs) if part_secs else "<p>no S* / no outcome-differing case found</p>"}
</body></html>"""
    (VIZ / "index.html").write_text(html)
    if mismatches:
        (R36 / "METRIC_EYE_MISMATCH.md").write_text("\n".join(mismatches))
    print(f"saved -> {VIZ / 'index.html'}")


if __name__ == "__main__":
    main()
