"""
Phase D — per-(object x prompt) HTML visualization.

For each combo: left scene = a compliant sample (V_FK=0 @ eps=0.01; if several,
the one with highest T_FK_b), right scene = a violating sample (V_FK=1, highest
V_tok). Shows: object cloud colored by OakBase part (blue=part1/target,
red=part2/forbidden, gray=other), hand FK link points (green; distal links
black), and the sample's own predicted contact tokens (diamonds colored by
their k-NN part label).

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/feasibility/phase_d_viz.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, "/workspace/dexter/scratch/main/lib")
sys.path.insert(0, "/workspace/dexter/scratch/screening/smoke_abc")
sys.path.insert(0, "/workspace/dexter/scratch/screening/phase1_2_ab_screen")
sys.path.insert(0, "/workspace/dexter/src")
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")

from ab_screen import build_xyzc_label_index_knn, label_points_knn  # noqa: E402
from compute_metrics import (  # noqa: E402
    CONTACT2FRAME,
    DISTAL_LINKS,
    build_link_local_points,
    fk_link_points,
)
from negation_probe import DEVICE  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

REPO = Path("/workspace/dexter")
SAMPLES_DIR = REPO / "scratch/feasibility/samples"
OUT_DIR = REPO / "scratch/feasibility/viz"
OUT_DIR.mkdir(exist_ok=True)
EPS_KEY = "0.01"


def pick_samples(rs):
    compliant = [r for r in rs if r["per_eps"][EPS_KEY]["V_FK"] == 0]
    violating = [r for r in rs if r["per_eps"][EPS_KEY]["V_FK"] == 1]
    comp = max(compliant, key=lambda r: (r["per_eps"][EPS_KEY]["T_FK_b"], -r["fk_min_dF"])) if compliant else None
    viol = max(violating, key=lambda r: (r["per_eps"][EPS_KEY]["V_tok"] if r["per_eps"][EPS_KEY]["V_tok"] == r["per_eps"][EPS_KEY]["V_tok"] else -1)) if violating else None
    return comp, viol


def add_sample_traces(fig, col, xyz, labels, info, sample, hand_model, link_local, xyz_tree, xyzc_labels):
    sub = np.random.RandomState(0).choice(len(xyz), 4000, replace=False)
    colors = np.where(labels[sub] == info["target"], "#1f77b4",
                      np.where(labels[sub] == info["avoid"], "#d62728", "#bbbbbb"))
    fig.add_trace(go.Scatter3d(x=xyz[sub, 0], y=xyz[sub, 1], z=xyz[sub, 2], mode="markers",
                               marker=dict(size=1.5, color=colors, opacity=0.5),
                               name="object (blue=part1 red=part2)"), row=1, col=col)
    a = np.array(sample_action(sample), dtype=np.float32).reshape(1, -1)[:, :28]
    fk = fk_link_points(hand_model, a, link_local)
    allfk = np.concatenate([v[0] for v in fk.values()])
    fig.add_trace(go.Scatter3d(x=allfk[::3, 0], y=allfk[::3, 1], z=allfk[::3, 2], mode="markers",
                               marker=dict(size=1.5, color="#2ca02c", opacity=0.6),
                               name="hand FK"), row=1, col=col)
    for l in DISTAL_LINKS:
        p = fk[CONTACT2FRAME[l]][0]
        fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers",
                                   marker=dict(size=2.5, color="black"),
                                   name=f"{l} FK", showlegend=(l == DISTAL_LINKS[0])), row=1, col=col)
    contacts = sample["contacts"]
    if contacts:
        pts = np.concatenate([np.asarray(v).reshape(-1, 3) for v in contacts.values()])
        labs = label_points_knn(pts, xyz_tree, xyzc_labels)
        ccol = np.where(labs == info["target"], "#1f77b4",
                        np.where(labs == info["avoid"], "#d62728", "#7f7f7f"))
        names = [l for l, arr in contacts.items() for _ in np.asarray(arr).reshape(-1, 3)]
        fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                                   marker=dict(size=6, color=ccol, symbol="diamond",
                                               line=dict(width=2, color="magenta")),
                                   text=names, name="predicted contacts"), row=1, col=col)


def sample_action(sample):
    return sample["action"]


def main():
    recs = json.loads((REPO / "scratch/feasibility/metrics_per_sample.json").read_text())
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    for obj, info in OBJECTS.items():
        xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
            info["scene"], info["category"], info["name"]
        )
        for cond in ["A", "C"]:
            rs = [r for r in recs if r["obj"] == obj and r["condition"] == cond]
            samples = json.loads((SAMPLES_DIR / f"{obj}_{cond}.json").read_text())
            extra = SAMPLES_DIR / f"{obj}_{cond}_extra32.json"
            if extra.exists():
                samples += json.loads(extra.read_text())
            comp, viol = pick_samples(rs)
            titles = []
            for tag, r in [("compliant V_FK=0", comp), ("violating V_FK=1", viol)]:
                if r is None:
                    titles.append(f"{tag}: (none)")
                else:
                    e = r["per_eps"][EPS_KEY]
                    titles.append(
                        f"{tag} | idx={r['sample_idx']} V_tok={e['V_tok']:.2f} "
                        f"T_FK_b={e['T_FK_b']} Tg_b={r['T_grasp_b']} "
                        f"cons={r['consistency_mean']*1000 if r['consistency_mean']==r['consistency_mean'] else float('nan'):.0f}mm"
                    )
            fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                                subplot_titles=titles)
            for col, r in [(1, comp), (2, viol)]:
                if r is None:
                    continue
                add_sample_traces(fig, col, xyz, xyzc_labels, info, samples[r["sample_idx"]],
                                  hand_model, link_local, xyz_tree, xyzc_labels)
            m = xyz.mean(axis=0)
            rng = 0.16
            scene = dict(
                xaxis=dict(range=[m[0]-rng, m[0]+rng]),
                yaxis=dict(range=[m[1]-rng, m[1]+rng]),
                zaxis=dict(range=[m[2]-rng, m[2]+rng]),
                aspectmode="cube",
            )
            fig.update_layout(scene=scene, scene2=scene, height=700, width=1400,
                              title=f"{obj} / prompt {cond} — eps=0.01 | prompt: {samples[0]['prompt']}")
            out = OUT_DIR / f"viz_{obj}_{cond}.html"
            fig.write_html(str(out), include_plotlyjs="cdn")
            print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
