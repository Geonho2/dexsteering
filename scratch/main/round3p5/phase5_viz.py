"""Round 3.5 Phase 5 -- visualization (BLOCKED-adapted).

(a) ESS trajectories: wineglass seed0 smoke cells lam in {8,16} (this round)
    + round3's lam=2 pilot cell for the same pair/seed, with the k/2=8
    resampling threshold and the "penalty-free particle count" floor marked.
(b) BoN@k budget curve (stored gen_A data) + SMC(P1 lam2)@16 reference
    horizontal line, 5-pair and 4-pair(-mug) averages.
(c) SMC(lam*) vs BoN particle 3D compare -- SKIPPED: lam* does not exist
    (Phase 2 BLOCKED); round3 viz Panel B already shows P0-vs-P1lam2.

Usage: python scratch/main/round3p5/phase5_viz.py   (CPU only)
"""

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"
R35 = REPO / "scratch/main/round3p5"
VIZ = R35 / "viz"
VIZ.mkdir(parents=True, exist_ok=True)

CURVE = json.loads((R35 / "bon_budget_curve.json").read_text())


def ess_plot():
    metas = {}
    p8 = R35 / "wineglass/smc_pred_P1_lam8/0/meta.json"
    p16 = R35 / "wineglass/smc_pred_P1_lam16/0/meta.json"
    p2 = ROUND3 / "wineglass/smc_pred_P1_lam2/0/meta.json"
    for lam, p in [(2, p2), (8, p8), (16, p16)]:
        if p.exists():
            metas[lam] = json.loads(p.read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    for lam, meta in sorted(metas.items()):
        ess = meta["ess_history"]
        steps = [e[0] for e in ess]
        vals = [e[1] for e in ess]
        ax.plot(steps, vals, marker="o", ms=3, label=f"lam={lam} (n_resample={meta['n_resample']})")
        for rs in meta.get("resample_steps", []):
            ax.axvline(rs, color="gray", ls=":", lw=0.8)
    ax.axhline(8, color="red", ls="--", lw=1, label="resample threshold k/2=8")
    ax.axhline(9, color="orange", ls=":", lw=1, label="penalty-free floor (~9, lam=16 smoke)")
    ax.set_xlabel("decode step")
    ax.set_ylabel("ESS")
    ax.set_ylim(0, 16.5)
    ax.set_title("wineglass seed0 -- ESS trajectory vs lambda (one-sided hinge floors above k/2)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = VIZ / "ess_trajectories.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def budget_plot():
    ks = [2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, key_avg, style in [("5-pair avg", "_avg_5pair", "-o"),
                                    ("4-pair avg (mug excluded)", "_avg_4pair_no_mug", "-s")]:
        row = CURVE[key_avg]
        vals = [row["BoN@2"], row["BoN@4"], row["BoN@8"], row["BoN@16"], row["BoN@32(pseudo)"]]
        ax.plot(ks, vals, style, label=f"BoN@k ({label})")
        ax.axhline(row["SMC(P1lam2)@16"], ls="--", lw=1,
                   color=ax.lines[-1].get_color(),
                   label=f"SMC(P1 lam2)@16 ({label}) = {row['SMC(P1lam2)@16']:.3f}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("BoN budget k (log2)")
    ax.set_ylabel("CSR (R3a+T1 selection, GT+tau_obj eval)")
    ax.set_title("BoN@k budget curve vs SMC(P1 lam2)@16 (stored data only)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = VIZ / "budget_curve.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    imgs = [("ESS trajectories (Phase 0 smoke + round3 lam=2)", ess_plot()),
            ("BoN@k budget curve + SMC reference (Phase 4 D5)", budget_plot())]
    sections = []
    for title, p in imgs:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        sections.append(f"<section><h2>{title}</h2><img src='data:image/png;base64,{b64}' style='max-width:100%'></section>")
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Round3.5 viz</title>
<style>body{{font-family:sans-serif;background:#111;color:#eee;margin:2rem}} img{{background:#fff}}</style>
</head><body>
<h1>Round 3.5 -- lambda sweep BLOCKED diagnostics + budget curve</h1>
<p>Phase 2 generation was BLOCKED (see BLOCKED_phase0.md): the one-sided hinge
potential floors ESS at the penalty-free particle count (~9/16 for wineglass),
mathematically above the k/2=8 resample threshold for any lambda.
Panel (c) (SMC lam* vs BoN 3D compare) skipped -- lam* does not exist.</p>
{"".join(sections)}
</body></html>"""
    (VIZ / "index.html").write_text(html)
    print(f"saved -> {VIZ / 'index.html'}")


if __name__ == "__main__":
    main()
