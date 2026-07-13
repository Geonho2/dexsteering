"""K=64 재판정용 추가 32샘플 (wineglass A만, seed 체계는 chunk_idx 4..7로 이어감)."""
import sys
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")
import sample_feasibility as sf

sf.K = 32
_orig = sf.run_object

def run_object_extra(model, preprocess, obj_name, info):
    import json, zlib
    import numpy as np
    import torch
    xyzc = np.load(sf.DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    cond = "A"
    prompt = info[f"prompt_{cond}"]
    records = []
    for chunk_idx in range(4, 8):  # continue seed scheme after the first 4 chunks
        b = 8
        seed = sf.SEED_BASE + zlib.crc32(f"{obj_name}/{cond}/{chunk_idx}".encode()) % 100000
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        pc, ids, mask, vid = sf.build_batch(preprocess, pc6, prompt, K=b)
        token_ids, parsed = sf.generate_with_tokens(model, pc, ids, mask, vid)
        for i in range(b):
            contacts = {l: np.asarray(v).reshape(-1, 3).tolist() for l, v in parsed["contacts"][i].items()}
            records.append(dict(obj=obj_name, scene=info["scene"], condition=cond, prompt=prompt,
                                sample_idx=32 + len(records), seed_chunk=seed, idx_in_chunk=i,
                                temperature=sf.TEMPERATURE, top_k=sf.TOP_K, max_new_tokens=sf.MAX_NEW_TOKENS,
                                raw_token_ids=token_ids[i].tolist(), contacts=contacts,
                                action=np.asarray(parsed["actions"][i]).reshape(-1).tolist()))
        del pc, ids, mask
        torch.cuda.empty_cache()
    out = sf.OUT_DIR / f"{obj_name}_{cond}_extra32.json"
    out.write_text(json.dumps(records))
    print(f"saved {len(records)} -> {out}", flush=True)

if __name__ == "__main__":
    model, preprocess, _, _ = sf.load_model()
    print("model loaded", flush=True)
    run_object_extra(model, preprocess, "wineglass", sf.OBJECTS["wineglass"])
