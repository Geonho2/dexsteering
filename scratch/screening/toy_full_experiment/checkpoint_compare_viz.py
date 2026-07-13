"""
Side-by-side checkpoint comparison: OLD (checkpoints/dexter_repo/final) vs FIXED
(checkpoints/dexter_repo_fixed), greedy decoding (T=0, top_k=None, K=1) so each
A/B/C condition yields exactly one deterministic grasp per checkpoint. Purpose:
directly see, in one view, how much better the fixed checkpoint's contact-token
position matches its own hand mesh compared to the old checkpoint -- no GT hand
needed, this is a checkpoint-vs-checkpoint comparison, not a vs-ground-truth one.

Per object (mug, knife), produces one HTML (saved locally only, not published)
with an A/B/C slider:
  - object point cloud (blue=target part, red=avoid part, gray=other)
  - OLD hand mesh + OLD's own decoded contact-token points, both orange
  - FIXED hand mesh + FIXED's own decoded contact-token points, both teal

Run from repo root:
    CUDA_VISIBLE_DEVICES=0 python scratch/screening/toy_full_experiment/checkpoint_compare_viz.py
"""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import DATA_ROOT, DEVICE, REPO, generate_chunked, load_model  # noqa: E402

sys.path.insert(0, str(Path("/workspace/dexter/scratch/screening/phase1_2_ab_screen")))
from ab_screen import build_xyzc_label_index_knn, contacts_to_points, label_points_knn  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from toy_full_experiment import MAX_NEW_TOKENS, OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_DIR = Path(__file__).parent
TEMPERATURE, TOP_K, K = 0.0, None, 1  # greedy — one deterministic grasp per condition

CHECKPOINTS = {
    "OLD": REPO / "checkpoints" / "dexter_repo" / "final",
    "FIXED": REPO / "checkpoints" / "dexter_repo_fixed",
}
CKPT_COLOR = {"OLD": "#e8702a", "FIXED": "#1b9e77"}  # orange, teal


def build_object_trace(xyz, xyzc_labels, target, avoid, max_points=4000):
    if len(xyz) > max_points:
        idx = np.random.RandomState(0).choice(len(xyz), max_points, replace=False)
        xyz, xyzc_labels = xyz[idx], xyzc_labels[idx]
    colors = np.where(xyzc_labels == target, "#1f77b4",
              np.where(xyzc_labels == avoid, "#d62728", "#bbbbbb"))
    return go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode="markers",
        marker=dict(size=2, color=colors, opacity=0.45),
        name="object (blue=target, red=avoid, gray=other)",
        hoverinfo="skip",
        showlegend=True,
    )


def build_ckpt_traces(hand_model, action_vec, contact_dict, xyz_tree, xyzc_labels, ckpt_tag, visible):
    color = CKPT_COLOR[ckpt_tag]
    action_t = torch.from_numpy(action_vec[:28]).float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        hand = hand_model(action_t, None, with_meshes=True)
    verts = hand["vertices"][0].cpu().numpy()
    faces = hand["faces"].cpu().numpy()
    mesh_trace = go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=0.45,
        name=f"{ckpt_tag} hand",
        visible=visible, showlegend=True, hoverinfo="skip",
    )

    pts = contacts_to_points(contact_dict)
    if len(pts) == 0:
        contact_trace = go.Scatter3d(x=[], y=[], z=[], mode="markers",
                                      visible=visible, showlegend=False)
    else:
        labels = label_points_knn(pts, xyz_tree, xyzc_labels)
        contact_trace = go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            marker=dict(size=10, color=color, symbol="diamond",
                        line=dict(width=2, color="#000000"), opacity=1.0),
            text=[str(lb) for lb in labels],
            hovertemplate="part=%{text}<extra></extra>",
            name=f"{ckpt_tag} contact tokens",
            visible=visible, showlegend=True,
        )
    return [mesh_trace, contact_trace]


def run_object(models, hand_model, obj_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )

    object_trace = build_object_trace(xyz, xyzc_labels, info["target"], info["avoid"])
    traces = [object_trace]  # index 0 always visible
    steps_meta = []

    for cond, prompt in info["prompts"].items():
        start_idx = len(traces)
        summary_bits = []
        for ckpt_tag, (model, preprocess) in models.items():
            out = generate_chunked(
                model, preprocess, pc6, prompt,
                K=K, temperature=TEMPERATURE, top_k=TOP_K,
                max_new_tokens=MAX_NEW_TOKENS, chunk_size=1,
            )
            action_vec = out["actions"][0]
            contact_dict = out["contacts"][0]
            traces.extend(build_ckpt_traces(
                hand_model, action_vec, contact_dict, xyz_tree, xyzc_labels,
                ckpt_tag, visible=(cond == "A")
            ))
            n_pts = len(contacts_to_points(contact_dict))
            summary_bits.append(f"{ckpt_tag}:{n_pts}pts")
        cond_idxs = list(range(start_idx, len(traces)))
        steps_meta.append(dict(cond=cond, cond_idxs=cond_idxs, summary=" ".join(summary_bits)))
        print(f"  [{obj_name}] {cond}: {' '.join(summary_bits)}")

    n_traces = len(traces)
    slider_steps = []
    for s in steps_meta:
        visible = [True] + [False] * (n_traces - 1)
        for ci in s["cond_idxs"]:
            visible[ci] = True
        slider_steps.append(dict(
            method="update",
            label=f"{s['cond']} ({s['summary']})",
            args=[{"visible": visible}],
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=(
            f"{obj_name} — greedy (T=0) checkpoint comparison — "
            f"target(blue)={info['target']} / avoid(red)={info['avoid']}<br>"
            f"<sub>orange = OLD (checkpoints/dexter_repo/final), "
            f"teal = FIXED (checkpoints/dexter_repo_fixed). Each checkpoint's hand "
            f"mesh and its own decoded contact-token points share its color. "
            f"No GT shown -- this is a checkpoint-vs-checkpoint comparison.</sub>"
        ),
        scene=dict(aspectmode="data"),
        height=850,
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="condition: "),
            steps=slider_steps,
        )],
    )
    out_path = OUT_DIR / f"viz_{obj_name}_checkpoint_compare.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"  saved {out_path}")


if __name__ == "__main__":
    print(f"device={DEVICE}  T={TEMPERATURE} (greedy)")
    models = {}
    for ckpt_tag, ckpt_dir in CHECKPOINTS.items():
        print(f"loading {ckpt_tag} ({ckpt_dir})...")
        model, preprocess, action_tok, cfg = load_model(ckpt_dir)
        models[ckpt_tag] = (model, preprocess)
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("both models loaded\n")

    for obj_name, info in OBJECTS.items():
        print(f"=== {obj_name} ===")
        run_object(models, hand_model, obj_name, info)

    print("\ndone")
