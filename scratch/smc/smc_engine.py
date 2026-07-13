"""
SMC steering engine for DextER (inference-time only).

k particles run in the batch dimension through a custom step-wise decode loop
(replicates the validated _prefill -> step forward -> _parse_generated path,
with the same GraspGrammarLogitsProcessor constraint and T/top_k sampling).

Weighting:
  - at every completed contact tuple <link><px><py><pz> of particle b:
      logw[b] += r_tok(p) = lam_minus * dn(d(p, F_delta)) - lam_plus * dn(d(p, P1))
  - tuple completions and <|joint_end|> are "boundaries": after any step where
    at least one particle hit a boundary, compute ESS over normalized weights
    and resample (multinomial) iff ESS < k/2, synchronizing sequences, KV
    cache, grammar-processor state, tuple-tracker state; weights reset to 0.
  - after generation: parse actions, run FK, logw[b] += lam_0 * r_FK(a_b);
    output = argmax-weight particle (all particles + logs are returned).

First token after prefill is sampled without the grammar mask, exactly like
the stock _generate_tokens path.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, "/workspace/dexter/src")
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")

from compute_metrics import build_link_local_points, fk_link_points  # noqa: E402

from dexter.models.dexter.generation_dexter import GraspGrammarLogitsProcessor  # noqa: E402

D_MAX = 0.05
EPS_TOK = 0.010  # 10mm -- diagnostic-only threshold for "penalty event" logging
                 # (round2 Stage 0-1). Does NOT feed back into r_tok/weighting;
                 # the reward itself stays the original continuous dn()-based
                 # formula, unchanged from round1.


def dn(x):
    return min(float(x), D_MAX) / D_MAX


class RewardContext:
    """Per-object KD-trees + reward functions + FK utilities.

    reward_mode="legacy" (default) reproduces round1/round2's r_tok formula
    byte-for-byte -- existing callers that don't pass reward_mode/eps/
    lam_hinge/use_mid_checkpoint are completely unaffected.

    reward_mode="hinge" is round3 Stage C's potential reparameterization
    (P1/P2/P3 pilot): r_j = -lam_hinge * max(0, 1 - d(p_j, F_delta)/eps),
    G_j = exp(r_j) (equivalent to the same additive logw accumulation, since
    log(prod G_j) = sum r_j -- no change to the SMC mechanics, only to what
    r_tok() computes). use_mid_checkpoint=True (P3 only) additionally adds a
    one-off G_mid = exp(-lam_mid * v) potential the instant the contact-tuple
    list closes (v = fraction of that particle's completed contact points
    within eps of F_delta).
    """

    def __init__(self, P1, F, all_pts, delta, tau_obj, hand_model, link_local,
                 lam_minus, lam_plus, lam_0, tau_c=0.005,
                 reward_mode="legacy", eps=None, lam_hinge=None,
                 use_mid_checkpoint=False, lam_mid=2.0,
                 hinge_lm=None, hinge_lp=None):
        self.P1_tree = cKDTree(P1)
        Fd = F[cKDTree(P1).query(F)[0] > delta]
        self.Fd_tree = cKDTree(Fd)
        self.obj_tree = cKDTree(all_pts)
        self.tau_obj = tau_obj
        self.tau_c = tau_c
        self.hand_model = hand_model
        self.link_local = link_local
        self.lam_minus, self.lam_plus, self.lam_0 = lam_minus, lam_plus, lam_0
        self.reward_mode = reward_mode
        self.eps = eps
        self.lam_hinge = lam_hinge
        self.use_mid_checkpoint = use_mid_checkpoint
        self.lam_mid = lam_mid
        # hinge_bi token-reward coefficients, kept SEPARATE from lam_minus/
        # lam_plus so the FK-final term (fk_stats.r_FK) stays frozen at the
        # round3 constants (5.0/2.0). round3.6 sweep uses hinge_lm/hinge_lp.
        self.hinge_lm = hinge_lm
        self.hinge_lp = hinge_lp

    def r_tok(self, p):
        """reward_mode="legacy": unchanged round1 formula. Also returns raw
        d_F so callers can log penalty events without re-querying the tree
        (round2 Stage 0-1 diagnostic addition -- does not alter `r`).
        reward_mode="hinge": round3 Stage C single-term hinge potential.
        reward_mode="hinge_bi": round3.6 bidirectional hinge -- the round3
        penalty term PLUS a hinge-form P1-proximity reward (restores the
        legacy P1-attraction that P1's penalty-only form dropped, which
        floored ESS at the penalty-free particle count; see
        round3p5/BLOCKED_phase0.md). Both terms use pred geometry (GT-free):
        r_j = -lam_minus*max(0, 1 - d(p,F_delta_pred)/eps)
              + lam_plus*max(0, 1 - d(p,P1_pred)/eps), eps shared."""
        d_F = self.Fd_tree.query(np.asarray(p, dtype=np.float64).reshape(1, 3))[0][0]
        if self.reward_mode == "hinge":
            r = -self.lam_hinge * max(0.0, 1.0 - d_F / self.eps)
            return r, float(d_F)
        if self.reward_mode == "hinge_bi":
            d_P1 = self.P1_tree.query(np.asarray(p, dtype=np.float64).reshape(1, 3))[0][0]
            r = (-self.hinge_lm * max(0.0, 1.0 - d_F / self.eps)
                 + self.hinge_lp * max(0.0, 1.0 - d_P1 / self.eps))
            return r, float(d_F)
        d_P1 = self.P1_tree.query(np.asarray(p, dtype=np.float64).reshape(1, 3))[0][0]
        r = self.lam_minus * dn(d_F) - self.lam_plus * dn(d_P1)
        return r, float(d_F)

    def mid_checkpoint(self, pts):
        """P3 only: one-off potential fired when the contact-tuple list
        closes. v = fraction of `pts` (this particle's completed contact
        points) within eps of F_delta. Returns the log-space contribution
        (-lam_mid * v), to be added into logw directly."""
        if not pts:
            return 0.0
        d = self.Fd_tree.query(np.asarray(pts, dtype=np.float64))[0]
        v = float(np.mean(d < self.eps))
        return -self.lam_mid * v

    def fk_stats(self, actions):
        """actions [B,28] -> per-sample dict(min_dF, min_dP1, gate_count, r_FK)."""
        fk = fk_link_points(self.hand_model, np.asarray(actions, dtype=np.float32), self.link_local)
        stats = []
        B = len(actions)
        dF = {k: self.Fd_tree.query(v.reshape(-1, 3))[0].reshape(v.shape[:2]).min(axis=1)
              for k, v in fk.items()}
        dP1 = {k: self.P1_tree.query(v.reshape(-1, 3))[0].reshape(v.shape[:2]).min(axis=1)
               for k, v in fk.items()}
        dobj = {k: self.obj_tree.query(v.reshape(-1, 3))[0].reshape(v.shape[:2]).min(axis=1)
                for k, v in fk.items()}
        for i in range(B):
            min_dF = min(d[i] for d in dF.values())
            min_dP1 = min(d[i] for d in dP1.values())
            gate = sum(d[i] < self.tau_c for d in dobj.values())
            r_fk = self.lam_minus * dn(min_dF) - self.lam_plus * dn(min_dP1)
            stats.append(dict(min_dF=float(min_dF), min_dP1=float(min_dP1),
                              gate_count=int(gate), r_FK=float(r_fk)))
        return stats, fk

    def success(self, stat, N=3):
        return int(stat["min_dF"] >= self.tau_obj and stat["gate_count"] >= N)


def _reorder_cache(cache, idx):
    if hasattr(cache, "key_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i].index_select(0, idx)
            cache.value_cache[i] = cache.value_cache[i].index_select(0, idx)
        return cache
    if hasattr(cache, "layers"):  # newer transformers Cache layout
        for layer in cache.layers:
            layer.keys = layer.keys.index_select(0, idx)
            layer.values = layer.values.index_select(0, idx)
        return cache
    raise TypeError(f"Unsupported cache type for reordering: {type(cache)}")


def _sample(logits, temperature, top_k, generator):
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_k is not None:
        top_p, top_i = torch.topk(probs, top_k, dim=-1)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)
        choice = torch.multinomial(top_p, 1, generator=generator).squeeze(-1)
        return top_i.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def smc_generate(model, preprocess, action_tok, pc6, prompt, k, reward_ctx,
                 seed, temperature=4.0, top_k=50, max_new_tokens=256,
                 ess_threshold=None, device="cuda", use_smc=True):
    """Returns dict with all particles, selected index, and step logs.

    use_smc=False degrades to plain parallel sampling with identical RNG
    consumption pattern (for controlled comparisons if needed).
    """
    from negation_probe import build_batch  # local import; sets no global state

    if ess_threshold is None:
        ess_threshold = k / 2

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    pc, ids, mask, vid = build_batch(preprocess, pc6, prompt, K=k)
    tok = action_tok
    pos_begin = tok.position_token_begin_idx
    pos_end = tok.position_token_end_idx
    joint_ids = set(tok.joint_name_to_token_id.values())
    joint_end_id = tok.joint_end_token_id
    eos_id = tok.base_tokenizer.eos_token_id
    bin_centers = tok.position_bin_centers

    action_end_id = tok.action_end_token_id
    processor = GraspGrammarLogitsProcessor.from_grasp_tokenizer(tok, action_dim=28)

    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        prefill = model._prefill(pc, ids, mask, vid)
    pkv = prefill["past_key_values"]
    pad_masks = prefill["pad_masks"]
    prefix_len = prefill["prefix_seq_len"]

    logits = prefill["first_token_logits"]
    gen = torch.zeros(k, 0, dtype=torch.long, device=device)
    logw = np.zeros(k)
    finished = torch.zeros(k, dtype=torch.bool, device=device)

    # tuple tracker
    pending_link = np.full(k, -1, dtype=np.int64)
    pos_buf = np.zeros((k, 3), dtype=np.int64)
    pos_cnt = np.zeros(k, dtype=np.int64)

    log = dict(ess=[], resample_steps=[], boundary_steps=[], r_tok_events=[[] for _ in range(k)],
               penalty_events=[[] for _ in range(k)])
    n_resample = 0
    ancestor = np.arange(k)  # round2 D-d: traces each current particle back to
                              # its origin-t=0 index, for lineage-collapse diagnostics
    contact_pts_so_far = [[] for _ in range(k)]  # round3 Stage C: P3 mid-checkpoint needs
                                                   # each particle's completed contact points

    for t in range(max_new_tokens):
        if t == 0:
            step_scores = logits  # first token unconstrained (matches stock path)
        else:
            step_scores = processor(gen, logits)
        next_tok = _sample(step_scores, temperature, top_k, generator)
        next_tok = torch.where(finished, torch.full_like(next_tok, eos_id), next_tok)
        gen = torch.cat([gen, next_tok.unsqueeze(1)], dim=1)
        # A particle is done once its action block closes: the action is the
        # payload, trailing tokens are never parsed, and letting later contact
        # blocks trigger resampling would clone completed actions (verified
        # particle-impoverishment failure mode in the first pilot).
        finished = finished | (next_tok == eos_id) | (next_tok == action_end_id)

        # ---- tuple boundary tracking + weight updates
        boundary = False
        toks = next_tok.cpu().numpy()
        for b in range(k):
            if finished[b] and toks[b] == eos_id:
                continue
            tb = int(toks[b])
            if tb in joint_ids:
                pending_link[b] = tb
                pos_cnt[b] = 0
            elif pending_link[b] >= 0 and pos_begin <= tb < pos_end:
                pos_buf[b, pos_cnt[b]] = tb - pos_begin
                pos_cnt[b] += 1
                if pos_cnt[b] == 3:
                    # position_bin_centers has n_position_bins-1 entries (edge
                    # midpoints), one fewer than the number of valid position
                    # TOKENS -- the stock decode path
                    # (action_tokenizer.py:598, decode_token_ids_to_position)
                    # already clips for exactly this reason; this manual loop
                    # was missing that clip (surfaced by round2's longer
                    # smcC_pred prompts, never hit by round1's short prompts).
                    idx = np.clip(pos_buf[b], 0, len(bin_centers) - 1)
                    p = bin_centers[idx]
                    contact_pts_so_far[b].append(p)
                    if use_smc:
                        r, d_F = reward_ctx.r_tok(p)
                        logw[b] += r
                        log["r_tok_events"][b].append(float(r))
                        log["penalty_events"][b].append(dict(
                            step=int(t), link_token=int(pending_link[b]),
                            d_F=float(d_F), is_penalty=bool(d_F < EPS_TOK),
                        ))
                    pending_link[b] = -1
                    pos_cnt[b] = 0
                    boundary = True
            elif tb == joint_end_id:
                if use_smc and getattr(reward_ctx, "use_mid_checkpoint", False):
                    logw[b] += reward_ctx.mid_checkpoint(contact_pts_so_far[b])
                pending_link[b] = -1
                pos_cnt[b] = 0
                boundary = True

        # ---- ESS check + resampling (contact-reasoning phase only: once any
        # particle has closed its action block, cloning it would duplicate a
        # finished action, so resampling is frozen from that point on)
        if use_smc and boundary and not bool(finished.any()):
            log["boundary_steps"].append(t)
            w = np.exp(logw - logw.max())
            w = w / w.sum()
            ess = 1.0 / np.sum(w ** 2)
            log["ess"].append((t, float(ess)))
            if ess < ess_threshold:
                idx_np = np.random.default_rng(seed * 100003 + t).choice(k, size=k, p=w)
                idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)
                gen = gen.index_select(0, idx)
                finished = finished.index_select(0, idx)
                pkv = _reorder_cache(pkv, idx)
                processor.phase = processor.phase.index_select(0, idx)
                processor.counter = processor.counter.index_select(0, idx)
                pending_link = pending_link[idx_np]
                pos_buf = pos_buf[idx_np]
                pos_cnt = pos_cnt[idx_np]
                contact_pts_so_far = [list(contact_pts_so_far[j]) for j in idx_np]
                log["r_tok_events"] = [list(log["r_tok_events"][j]) for j in idx_np]
                log["penalty_events"] = [list(log["penalty_events"][j]) for j in idx_np]
                ancestor = ancestor[idx_np]
                logw = np.zeros(k)  # weight reset
                n_resample += 1
                log["resample_steps"].append(t)

        if bool(finished.all()):
            break

        attn = torch.cat([pad_masks.long(),
                          torch.ones(k, gen.shape[1], dtype=torch.long, device=device)], dim=1)
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            out = model.vlm(
                input_ids=next_tok.unsqueeze(1),
                attention_mask=attn,
                past_key_values=pkv,
                cache_position=torch.tensor([prefix_len + gen.shape[1] - 1], device=device),
                use_cache=True,
            )
        pkv = out.past_key_values
        logits = out.logits[:, -1]

    # ---- parse all particles
    gen_list = gen.cpu().numpy()
    actions, contacts, parse_ok = [], [], []
    for b in range(k):
        try:
            parsed = tok.parse_ecot_output(gen_list[b].tolist(), action_dim=28)
            res = model.postprocess_transforms({"tokenized_actions": parsed["predicted_action"]})
            a = np.asarray(res["actions"]).reshape(-1)[:28]
            ok = np.isfinite(a).all()
        except Exception:
            parsed, a, ok = {"contact_reasoning": {}}, np.zeros(28, dtype=np.float32), False
        actions.append(a)
        contacts.append({j: np.asarray(p).reshape(-1, 3).tolist()
                         for j, p in parsed["contact_reasoning"].items()})
        parse_ok.append(bool(ok))
    actions = np.stack(actions).astype(np.float32)

    stats, _fk = reward_ctx.fk_stats(actions)
    final_logw = logw.copy()
    for b in range(k):
        if use_smc:
            final_logw[b] += reward_ctx.lam_0 * stats[b]["r_FK"]
        if not parse_ok[b]:
            final_logw[b] -= 1e9
    sel = int(np.argmax(final_logw))
    log["final_ancestor"] = ancestor.tolist()
    log["n_unique_ancestors"] = int(len(set(ancestor.tolist())))

    return dict(
        selected=sel,
        actions=actions.tolist(),
        contacts=contacts,
        parse_ok=parse_ok,
        raw_token_ids=[g.tolist() for g in gen_list],
        logw_contact=logw.tolist(),
        final_logw=final_logw.tolist(),
        fk_stats=stats,
        n_resample=n_resample,
        log=log,
        seed=int(seed),
        prompt=prompt,
        k=k,
    )
