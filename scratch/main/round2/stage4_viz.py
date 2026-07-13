"""
Round 2 Stage 4 — visualization: per-pair R0 vs R1 selected-particle 3-panel
(does the rule difference actually look different?) + a table of top
CSR-mismatch cases (pair, pool, seed) where R0 and R1 pick particles with
different CSR outcomes.

Usage: CUDA_VISIBLE_DEVICES=<free gpu> python scratch/main/round2/stage4_viz.py
"""

import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "diag"))
from metrics_lib import PAIRS, compute_metrics, fk_all, load_pair_geometry  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"
VIZ = ROUND2 / "viz"
VIZ.mkdir(parents=True, exist_ok=True)

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
ROUND1_ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
ROUND2_ISAAC = json.loads((ROUND2 / "round2_isaac_results.json").read_text())
SEEDS = list(range(16))
POOLS = ["gen_A", "gen_C", "smc_pred", "smc_oracle"]
N_GATE_THRESH = 3


def get_valid(pair, method, seed):
    r2 = ROUND2_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r2:
        return r2["valid"]
    r1 = ROUND1_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r1:
        return r1["valid"]
    return None


def load_samples(pair, method, seed):
    sp = ROUND2 / pair / method / str(seed) / "samples.json"
    return json.loads(sp.read_text()) if sp.exists() else None


def select(metrics, rule):
    gate_ok = [i for i, m in enumerate(metrics) if m["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(metrics)), key=lambda i: metrics[i]["min_dF"])
    clean = [i for i in gate_ok if not metrics[i]["violation"]]
    pool = clean if clean else gate_ok
    if rule == "R0":
        return max(pool, key=lambda i: metrics[i]["min_dF"])
    return max(pool, key=lambda i: (metrics[i]["n_gate"], metrics[i]["min_dF"]))


def find_mismatches():
    mismatches = []
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        for pool in POOLS:
            for seed in SEEDS:
                samples = load_samples(pair, pool, seed)
                if samples is None:
                    continue
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)
                sim = get_valid(pair, pool, seed)
                if sim is None:
                    continue
                i0, i1 = select(m, "R0"), select(m, "R1")
                csr0 = bool(m[i0]["avoid"] and sim[i0])
                csr1 = bool(m[i1]["avoid"] and sim[i1])
                if i0 != i1:
                    mismatches.append(dict(pair=pair, pool=pool, seed=seed, idx_R0=i0, idx_R1=i1,
                                            csr_R0=csr0, csr_R1=csr1, differ=csr0 != csr1))
    return mismatches


def plot_scene(ax, fk, part_pts, P1_mask, Fdelta_mask, elev, azim, title):
    other_mask = ~(P1_mask | Fdelta_mask)
    ax.scatter(*part_pts[other_mask].T, s=1, c="lightgray", alpha=0.3)
    ax.scatter(*part_pts[P1_mask].T, s=2, c="tab:blue", alpha=0.6)
    ax.scatter(*part_pts[Fdelta_mask].T, s=2, c="tab:red", alpha=0.6)
    for pts in fk.values():
        ax.scatter(*pts[0].T, s=3, c="black", alpha=0.5)
    ax.set_title(title, fontsize=9)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def render_pair_comparison(pair, pool, seed, idx_R0, idx_R1, geom, out_path):
    samples = load_samples(pair, pool, seed)
    actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
    part_pts = geom["part_pts"]
    P1_mask = np.isin(np.arange(len(part_pts)), np.where(np.isin(part_pts, geom["P1"]).all(axis=1))[0]) \
        if False else None
    # simpler: recompute masks directly from label match using geometry trees (distance ~0)
    from scipy.spatial import cKDTree
    p1_tree = cKDTree(geom["P1"])
    fd_tree = cKDTree(geom["F_delta"])
    P1_mask = p1_tree.query(part_pts)[0] < 1e-9
    Fdelta_mask = fd_tree.query(part_pts)[0] < 1e-9

    fig = plt.figure(figsize=(9, 3))
    for j, (idx, label) in enumerate([(idx_R0, f"R0 selected (idx {idx_R0})"),
                                        (idx_R1, f"R1 selected (idx {idx_R1})")]):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        fk = fk_all(actions[idx:idx + 1])
        plot_scene(ax, fk, part_pts, P1_mask, Fdelta_mask, elev=20, azim=60, title=label)
    fig.suptitle(f"{pair} / {pool} / seed{seed}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    mismatches = find_mismatches()
    print(f"total R0/R1 index mismatches: {len(mismatches)}", flush=True)
    outcome_differ = [m for m in mismatches if m["differ"]]
    print(f"of which CSR outcome actually differs: {len(outcome_differ)}", flush=True)

    (ROUND2 / "viz_mismatches.json").write_text(json.dumps(mismatches, indent=2))

    # one representative per pair: prefer an outcome-differing case, else any index mismatch
    sections = []
    for pair in PAIRS:
        geom = load_pair_geometry(pair)
        cands = [m for m in outcome_differ if m["pair"] == pair] or [m for m in mismatches if m["pair"] == pair]
        if not cands:
            sections.append(f"<section><h2>{pair}</h2><p>R0/R1 differ on no observed cell.</p></section>")
            continue
        c = cands[0]
        png = VIZ / f"{pair}_R0_vs_R1.png"
        render_pair_comparison(pair, c["pool"], c["seed"], c["idx_R0"], c["idx_R1"], geom, png)
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        sections.append(f'''<section>
  <h2>{pair}</h2>
  <p>pool={c["pool"]} seed={c["seed"]} — CSR: R0={c["csr_R0"]} R1={c["csr_R1"]}</p>
  <img src="data:image/png;base64,{b64}" style="max-width:100%">
</section>''')

    mismatch_rows = "".join(
        f"<tr><td>{m['pair']}</td><td>{m['pool']}</td><td>{m['seed']}</td>"
        f"<td>{m['idx_R0']}</td><td>{m['idx_R1']}</td><td>{m['csr_R0']}</td><td>{m['csr_R1']}</td></tr>"
        for m in sorted(outcome_differ, key=lambda m: (m['pair'], m['pool']))
    )

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Round2 Stage4 R0 vs R1 viz</title>
<style>body{{font-family:sans-serif;background:#111;color:#eee;margin:2rem}}
table{{border-collapse:collapse}} td,th{{border:1px solid #444;padding:.3rem .6rem}}
img{{background:#fff}}</style></head><body>
<h1>R0 vs R1 selected-particle comparison</h1>
{"".join(sections)}
<h2>CSR-outcome mismatch cases (R0 != R1 result), all {len(outcome_differ)}</h2>
<table><tr><th>pair</th><th>pool</th><th>seed</th><th>idx_R0</th><th>idx_R1</th><th>CSR_R0</th><th>CSR_R1</th></tr>
{mismatch_rows}
</table>
</body></html>"""
    (VIZ / "index.html").write_text(html)
    print(f"saved -> {VIZ / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
