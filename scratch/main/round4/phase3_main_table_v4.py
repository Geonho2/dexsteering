"""Round 4 Phase 3 -- main table v4 (N=16, all post-hoc from stored data).

Rows: GT | Base(A) | Base(C) | BoN-C(R3a+T1) | BoN-A(R3a+T1) [ours] |
      BoN-A(oracle mask) [*] | oracle-selection upper [headroom].
Metrics: CSR (headline), SimSuccess, AvoidRate, FCR. Seeds 0-15 (N=16, per-cell
SE ~0.11). Base(A/C) = per-particle mean (no selection). mug reported in a
separate block (hard-case). decompose provenance = Phase 1 cache (the staged
grip_prompt equals the hand-authored prompt_A the gen_A pool was generated
with; V1/V2/V3 certify the LLM decompose reproduces it).

Data: round3 gt_metrics.json (n_gate, violation[GT], avoid, min_dF[GT],
min_dF_pred, FCR, sim, per seed 0-15) + analytic_scores.json (Q1).

Usage: python scratch/main/round4/phase3_main_table_v4.py
"""
import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND3 = REPO / "scratch/main/round3"
R4 = REPO / "scratch/main/round4"

GT_M = json.loads((ROUND3 / "gt_metrics.json").read_text())
SC = json.loads((ROUND3 / "analytic_scores.json").read_text())
MT1 = json.loads((ROUND1 / "main_table.json").read_text())

PAIRS = ["wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]  # main block
MUG = "mug"
SEEDS = [str(s) for s in range(16)]
N_GATE = 3
T1 = 0.010


def pool(pair, method):
    gt = GT_M.get(pair, {}).get(method, {})
    sc = SC.get(pair, {}).get(method, {})
    out = {}
    for seed in SEEDS:
        gl, sl = gt.get(seed), sc.get(seed)
        if gl is None or sl is None:
            continue
        sidx = {d["sample_idx"]: d for d in sl}
        ms = []
        for g in gl:
            s = sidx.get(g["sample_idx"])
            if s is None or g.get("sim") is None:
                continue
            m = dict(g); m["Q1"] = s["Q1"]; ms.append(m)
        if ms:
            out[seed] = ms
    return out


def sel_r3a(m, dist_key):
    gate = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE]
    if not gate:
        return max(range(len(m)), key=lambda i: m[i][dist_key])
    clean = [i for i in gate if m[i][dist_key] >= T1]
    if not clean:
        return max(gate, key=lambda i: m[i][dist_key])
    return max(clean, key=lambda i: m[i]["Q1"])


def base_metrics(pl):
    csr, sim, avd, fcr = [], [], [], []
    for m in pl.values():
        csr.append(np.mean([bool(x["avoid"] and x["sim"]) for x in m]))
        sim.append(np.mean([x["sim"] for x in m]))
        avd.append(np.mean([x["avoid"] for x in m]))
        fcr.append(np.mean([x["FCR"] for x in m]))
    return agg(csr, sim, avd, fcr)


def sel_metrics(pl, dist_key):
    csr, sim, avd, fcr = [], [], [], []
    for m in pl.values():
        i = sel_r3a(m, dist_key)
        csr.append(float(m[i]["avoid"] and m[i]["sim"]))
        sim.append(float(m[i]["sim"])); avd.append(float(m[i]["avoid"])); fcr.append(m[i]["FCR"])
    return agg(csr, sim, avd, fcr)


def headroom(pl):
    csr = [float(max(bool(x["avoid"] and x["sim"]) for x in m)) for m in pl.values()]
    return dict(CSR=float(np.mean(csr)), CSR_se=float(np.std(csr) / np.sqrt(len(csr))) if csr else float("nan"),
                SimSuccess=None, AvoidRate=None, FCR=None, n_seeds=len(csr))


def agg(csr, sim, avd, fcr):
    def ms(x):
        return float(np.mean(x)), (float(np.std(x) / np.sqrt(len(x))) if x else float("nan"))
    c, cse = ms(csr)
    return dict(CSR=c, CSR_se=cse, SimSuccess=ms(sim)[0], AvoidRate=ms(avd)[0], FCR=ms(fcr)[0], n_seeds=len(csr))


def gt_row(pair):
    r = MT1[pair]["rows"]["GT"]
    return dict(CSR=r["CSR"], CSR_se=None, SimSuccess=r["SimSuccess"], AvoidRate=r["AvoidRate"],
                FCR=r["FCR"], n_seeds=r["n"], note="GT part1-intent subset")


def build(pair):
    gA, gC = pool(pair, "gen_A"), pool(pair, "gen_C")
    return {
        "GT": gt_row(pair),
        "Base(A)": base_metrics(gA),
        "Base(C)": base_metrics(gC),
        "BoN-C(R3a+T1)": sel_metrics(gC, "min_dF_pred"),
        "BoN-A(R3a+T1) [ours]": sel_metrics(gA, "min_dF_pred"),
        "BoN-A(oracle mask) [*]": sel_metrics(gA, "min_dF"),
        "oracle-selection upper [headroom]": headroom(gA),
    }


def main():
    out = {"main_block": {p: build(p) for p in PAIRS}, "mug_hard_case": build(MUG)}

    # averages over the 4 main-block pairs (mug excluded)
    rows = list(out["main_block"]["wineglass"].keys())
    avg = {}
    for row in rows:
        vals = [out["main_block"][p][row]["CSR"] for p in PAIRS]
        avg[row] = float(np.mean(vals))
    out["main_block_avg_CSR_4pair"] = avg

    (R4 / "main_table_v4.json").write_text(json.dumps(out, indent=2))

    def fmt(r):
        c = r["CSR"]
        se = r.get("CSR_se")
        s = f"{c:.3f}" if c is not None else "—"
        if se:
            s += f"±{se:.2f}"
        return s
    print("=== main table v4 (CSR, N=16) ===")
    hdr = ["pair"] + rows
    print(" | ".join(hdr))
    for p in PAIRS:
        print(f"{p:16s} | " + " | ".join(fmt(out['main_block'][p][r]) for r in rows))
    print(f"{'AVG(4pair)':16s} | " + " | ".join(f"{avg[r]:.3f}" for r in rows))
    print(f"{'mug[hard]':16s} | " + " | ".join(fmt(out['mug_hard_case'][r]) for r in rows))
    # wineglass BoN-C vs BoN-A watch
    w = out["main_block"]["wineglass"]
    print(f"\nwineglass watch: BoN-C={w['BoN-C(R3a+T1)']['CSR']:.3f} vs BoN-A={w['BoN-A(R3a+T1) [ours]']['CSR']:.3f} "
          f"(N=8에서 0.812 vs 0.688 역전 관찰됨)")
    print(f"saved -> {R4/'main_table_v4.json'}")


if __name__ == "__main__":
    main()
