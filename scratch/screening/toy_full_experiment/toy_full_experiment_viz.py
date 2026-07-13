"""
Visualization for the toy_full_experiment.py results (K=32, T=4.0, top_k=50,
mug+knife, dexter_repo_fixed). toy_full_experiment.py only saved aggregate
metrics (FRC/leak/CD/Con) to JSON; this script re-runs the *same* generation
(same prompts/K/T/top_k/chunk_size) and instead saves the per-sample contact
points + a subset of hand meshes so the A->C anti-correlate finding can be
inspected visually, per object.

Per object, produces one HTML (saved locally only, not published) with an A/B/C
slider showing:
  - the object point cloud (blue=target part, red=avoid part, gray=other)
  - N_MESH_SHOWN sampled hands per condition, each assigned its own fixed
    color (same sample index -> same color across A/B/C), and *that sample's
    own* decoded contact-token points drawn in the *same* color -- this is
    the direct visual check for "does this particular grasp's contact token
    actually sit on this particular hand's surface", i.e. whether
    contact-token/grasp pairing is correct post-fix. (Coloring points by
    landed-part instead, as an earlier version of this script did, answers a
    different question -- FRC distribution -- and obscures the per-sample
    pairing.)
  - the common GT hand mesh (condition A's real grasps.json grasp) as a solid
    gray reference mesh, always visible

Run from repo root:
    CUDA_VISIBLE_DEVICES=0 python scratch/screening/toy_full_experiment/toy_full_experiment_viz.py
"""

import json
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
from toy_full_experiment import K, MAX_NEW_TOKENS, OBJECTS, TEMPERATURE, TOP_K, CHUNK_SIZE, load_gt_action  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_DIR = Path(__file__).parent
N_MESH_SHOWN = 2  # sampled hand meshes drawn per condition (kept low: each mesh trace is ~1MB in the exported HTML)
# one fixed color per sample slot, reused across A/B/C so "sample 1" always reads
# as the same color -- distinct from GT gray and from each other (CVD-safe pair)
SAMPLE_COLORS = ["#e8702a", "#1b9e77"]  # orange, teal
GT_COLOR = "#666666"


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


def build_sample_traces(hand_model, actions, contacts, xyz_tree, xyzc_labels, cond, visible,
                         n_shown=N_MESH_SHOWN):
    """For a handful of individual samples, build (hand mesh, own contact points)
    pairs sharing one color per sample slot -- the direct token<->grasp check."""
    idx = np.linspace(0, len(actions) - 1, min(n_shown, len(actions))).astype(int)
    action_t = torch.from_numpy(actions[idx, :28]).float().to(DEVICE)
    with torch.no_grad():
        hand = hand_model(action_t, None, with_meshes=True)

    traces = []
    for slot, i in enumerate(idx):
        color = SAMPLE_COLORS[slot % len(SAMPLE_COLORS)]
        verts = hand["vertices"][slot].cpu().numpy()
        faces = hand["faces"].cpu().numpy()
        traces.append(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=color, opacity=0.45,
            name=f"sample {slot + 1} hand ({cond})",
            visible=visible, showlegend=True, hoverinfo="skip",
        ))

        pts = contacts_to_points(contacts[i])
        if len(pts) == 0:
            traces.append(go.Scatter3d(x=[], y=[], z=[], mode="markers",
                                        visible=visible, showlegend=False))
            continue
        labels = label_points_knn(pts, xyz_tree, xyzc_labels)
        traces.append(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            marker=dict(size=10, color=color, symbol="diamond",
                        line=dict(width=2, color="#000000"), opacity=1.0),
            text=[str(lb) for lb in labels],
            hovertemplate="part=%{text}<extra></extra>",
            name=f"sample {slot + 1} contact tokens ({cond})",
            visible=visible, showlegend=True,
        ))
    return traces


def build_gt_hand_trace(hand_model, gt_action, visible=True):
    action_t = torch.from_numpy(gt_action[:28]).float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        hand = hand_model(action_t, None, with_meshes=True)
    verts = hand["vertices"][0].cpu().numpy()
    faces = hand["faces"].cpu().numpy()
    return go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="#666666", opacity=0.35,
        name="GT hand (condition A's real grasp)",
        visible=visible, showlegend=True, hoverinfo="skip",
    )


def run_object(model, preprocess, hand_model, obj_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )
    gt_action = load_gt_action(info["scene"], info["gt_query_idx"])

    object_trace = build_object_trace(xyz, xyzc_labels, info["target"], info["avoid"])
    gt_trace = build_gt_hand_trace(hand_model, gt_action, visible=True)
    traces = [object_trace, gt_trace]  # indices 0,1 always visible
    steps_meta = []

    for cond, prompt in info["prompts"].items():
        print(f"  [{obj_name}] generating K={K} for condition {cond}...")
        out = generate_chunked(
            model, preprocess, pc6, prompt,
            K=K, temperature=TEMPERATURE, top_k=TOP_K,
            max_new_tokens=MAX_NEW_TOKENS, chunk_size=CHUNK_SIZE,
        )
        actions, contacts = out["actions"], out["contacts"]

        # FRC over all K samples (for the slider label only -- not plotted, to
        # keep the scene focused on the per-sample mesh<->contact pairing)
        n_avoid, n_total = 0, 0
        for cdict in contacts:
            pts = contacts_to_points(cdict)
            if len(pts) == 0:
                continue
            labels = label_points_knn(pts, xyz_tree, xyzc_labels)
            n_total += len(pts)
            n_avoid += int((labels == info["avoid"]).sum())

        is_first = (cond == "A")
        start_idx = len(traces)
        traces.extend(build_sample_traces(
            hand_model, actions, contacts, xyz_tree, xyzc_labels, cond, is_first
        ))
        cond_idxs = list(range(start_idx, len(traces)))

        steps_meta.append(dict(
            cond=cond, cond_idxs=cond_idxs,
            n_avoid=n_avoid, n_total=n_total,
            frc=(n_avoid / n_total) if n_total else float("nan"),
        ))
        print(f"    {cond}: FRC over K={K}: {n_avoid}/{n_total} on avoid part")

    n_traces = len(traces)
    slider_steps = []
    for s in steps_meta:
        visible = [True, True] + [False] * (n_traces - 2)
        for ci in s["cond_idxs"]:
            visible[ci] = True
        slider_steps.append(dict(
            method="update",
            label=f"{s['cond']} (K={K} FRC={s['frc']:.2f}, {s['n_avoid']}/{s['n_total']} on avoid)",
            args=[{"visible": visible}],
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=(
            f"{obj_name} (toy K={K} T={TEMPERATURE}) — target(blue)={info['target']} / "
            f"avoid(red)={info['avoid']}<br>"
            f"<sub>{N_MESH_SHOWN} individually-sampled hands per condition, each own "
            f"color (sample 1={SAMPLE_COLORS[0]}, sample 2={SAMPLE_COLORS[1]}) -- that "
            f"sample's hand mesh AND its own decoded contact-token points share the "
            f"same color, so you can check per-sample whether the token sits on that "
            f"hand's surface. Gray = GT hand (condition A's real grasp). Slider FRC is "
            f"computed over all K={K} samples (not just the 2 shown).</sub>"
        ),
        scene=dict(aspectmode="data"),
        height=850,
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="condition: "),
            steps=slider_steps,
        )],
    )
    out_path = OUT_DIR / f"viz_{obj_name}_toy.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"  saved {out_path}")


if __name__ == "__main__":
    print(f"device={DEVICE}  K={K} T={TEMPERATURE} top_k={TOP_K}")
    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("model loaded")

    for obj_name, info in OBJECTS.items():
        print(f"\n=== {obj_name} ===")
        run_object(model, preprocess, hand_model, obj_name, info)

    print("\ndone")
