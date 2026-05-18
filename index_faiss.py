import os
import json
import numpy as np
import faiss
from pathlib import Path
from tqdm import tqdm
from natsort import natsorted  # pip install natsort (just helps sort shard_00000, shard_00001, ...)

bank_dir = Path("/mnt/localssd/imagenet_rae_bank")

# find all shard feature files
feat_files = [f for f in os.listdir(bank_dir) if f.startswith("feats_shard_") and f.endswith(".npy")]
feat_files = natsorted(feat_files)  # ensure 00000,00001,... order

print("Found shards:", feat_files)

# We will:
# 1. Create the FAISS index (IndexFlatL2 wrapped in IndexIDMap).
# 2. Stream each shard: load feats_shard_k.npy (float16), cast -> float32,
#    generate global IDs for its rows,
#    add_with_ids() into the index.
# 3. Track ID ranges in a metadata list.

index_flat = None
id_map_meta = []  # list of dicts: {"shard": "00000", "start": start_id, "count": count}

next_global_id = 0


for shard_idx, shard_fname in tqdm(enumerate(feat_files)):
    shard_path = bank_dir / shard_fname
    shard_id = shard_fname.split("feats_shard_")[1].split(".npy")[0]  # "00000", "00001", ...

    # ---- load shard feats ----
    feats_fp16 = np.load(shard_path)  # shape [N_shard, 768], dtype float16
    # FAISS expects float32
    feats_f32 = feats_fp16.astype(np.float32)

    N_shard, dim = feats_f32.shape
    print(f"Loading shard {shard_id}: {feats_f32.shape}")

    # ---- init index on first shard ----
    if index_flat is None:
        # base index: exact L2
        base_index = faiss.IndexFlatL2(dim)

        # wrap with IDMap so we can control vector IDs
        index_flat = faiss.IndexIDMap2(base_index)

        
    # ---- build ID array for this shard ----
    # global IDs [next_global_id, next_global_id+1, ..., next_global_id+N_shard-1]
    ids_this_shard = np.arange(next_global_id,
                               next_global_id + N_shard,
                               dtype=np.int64)

    # ---- add into FAISS ----
    index_flat.add_with_ids(feats_f32, ids_this_shard)

    # ---- record metadata range ----
    id_map_meta.append({
        "shard": shard_id,
        "start": int(next_global_id),
        "count": int(N_shard),
    })

    next_global_id += N_shard

print("Total vectors indexed:", index_flat.ntotal)

# ---- save FAISS index ----
breakpoint()
faiss.write_index(index_flat, str(bank_dir / "faiss_index.flatl2.index"))

# ---- save ID map metadata ----
with open(bank_dir / "id_map_meta.json", "w") as f:
    json.dump(id_map_meta, f, indent=2)

print("Index and metadata saved.")
