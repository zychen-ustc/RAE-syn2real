import os
import json
import numpy as np
import faiss
from pathlib import Path
from tqdm import tqdm
from natsort import natsorted
import random

########################################
# Config
########################################

bank_dir = Path("/mnt/ultracube/zec016/RAE/imagenet_rae_bank_pixel_norandom/")

# RAE feature dim
DIM = 768

# IVF-PQ settings (tune these if needed)
NLIST = 4096            # number of coarse clusters
M = 16                  # number of PQ subvectors (DIM must be divisible by M)
NBITS = 8               # bits per subvector codebook (8 -> 256 codewords each)

TRAIN_SAMPLES_PER_SHARD = 20000  # how many patch vectors to pull from each shard for training
MAX_TRAIN = 2_000_000            # hard cap on total train vectors to control RAM
RANDOM_SEED = 1234

index_out_path = bank_dir / "faiss_index.ivfpq.index"
idmap_meta_out_path = bank_dir / "id_map_meta.json"

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

########################################
# 1. Discover shard feature files
########################################

feat_files = [f for f in os.listdir(bank_dir) if f.startswith("feats_shard_") and f.endswith(".npy")]
feat_files = natsorted(feat_files)  # 00000, 00001, ...

print("Found shards:", feat_files)
print("Total shards:", len(feat_files))

########################################
# 2. First pass: build training matrix for IVF-PQ
#
# We can't train IVF-PQ on all vectors (too big),
# so we randomly sample up to TRAIN_SAMPLES_PER_SHARD from each shard,
# then (optionally) downsample again to MAX_TRAIN total.
########################################

train_samples_list = []

for shard_fname in tqdm(feat_files, desc="Sampling training data"):
    shard_path = bank_dir / shard_fname

    # load shard feats in float16 without pulling entire array into a new copy unnecessarily
    feats_fp16 = np.load(shard_path, mmap_mode="r")  # [N_shard, DIM], float16
    N_shard = feats_fp16.shape[0]

    # choose at most TRAIN_SAMPLES_PER_SHARD rows from this shard
    if N_shard <= TRAIN_SAMPLES_PER_SHARD:
        idxs = np.arange(N_shard)
    else:
        idxs = np.random.choice(N_shard, size=TRAIN_SAMPLES_PER_SHARD, replace=False)

    # grab those rows, cast to float32
    subset = feats_fp16[idxs].astype(np.float32)  # [k, DIM]
    train_samples_list.append(subset)

# concatenate all sampled rows
train_mat = np.concatenate(train_samples_list, axis=0)  # [N_train, DIM] float32
print("Raw training set shape:", train_mat.shape)

# enforce global cap
if train_mat.shape[0] > MAX_TRAIN:
    idxs = np.random.choice(train_mat.shape[0], size=MAX_TRAIN, replace=False)
    train_mat = train_mat[idxs]
    print("Downsampled training set shape:", train_mat.shape)

########################################
# 3. Train IVF-PQ index
#
# We create an IVF-PQ index:
#  - coarse quantizer (IndexFlatL2)
#  - IndexIVFPQ with NLIST coarse lists, PQ with (M, NBITS)
#
# After training, we'll wrap it in IndexIDMap2 so we can do add_with_ids.
########################################

print("Training IVF-PQ index...")
quantizer = faiss.IndexFlatL2(DIM)
index_ivfpq = faiss.IndexIVFPQ(quantizer, DIM, NLIST, M, NBITS)
index_ivfpq.train(train_mat)  # k-means etc. (CPU)
print("Training done.")

# Wrap in IDMap so we can control IDs
index_with_ids_cpu = faiss.IndexIDMap2(index_ivfpq)

# Move to GPU
res = faiss.StandardGpuResources()  # GPU resources
index_gpu = faiss.index_cpu_to_gpu(res, 0, index_with_ids_cpu) 

########################################
# 4. Second pass: stream all shards, assign global IDs, add to FAISS
#
# This replaces your original "index_flat.add_with_ids" loop.
# The logic is the same, just using the IVF-PQ index_with_ids now.
########################################

id_map_meta = []  # [{"shard": "00000", "start": global_start, "count": N_shard}, ...]
next_global_id = 0

for shard_idx, shard_fname in tqdm(list(enumerate(feat_files)), desc="Adding shards to IVF-PQ index"):
    shard_path = bank_dir / shard_fname
    shard_id = shard_fname.split("feats_shard_")[1].split(".npy")[0]  # "00000", etc.

    # ---- load shard feats ----
    feats_fp16 = np.load(shard_path, mmap_mode="r")  # [N_shard, DIM], float16
    feats_f32 = feats_fp16.astype(np.float32)        # cast to float32 for FAISS

    N_shard, dim = feats_f32.shape
    assert dim == DIM, f"Dim mismatch: got {dim}, expected {DIM}"

    print(f"Loading shard {shard_id}: {feats_f32.shape}")

    # ---- build ID array for this shard ----
    # global IDs [next_global_id, ..., next_global_id + N_shard - 1]
    ids_this_shard = np.arange(
        next_global_id,
        next_global_id + N_shard,
        dtype=np.int64
    )

    # ---- add to IVF-PQ index ----
    # vectors will be PQ-compressed and assigned to IVF lists internally
    index_gpu.add_with_ids(feats_f32, ids_this_shard)

    # ---- record metadata range ----
    id_map_meta.append({
        "shard": shard_id,
        "start": int(next_global_id),
        "count": int(N_shard),
    })

    next_global_id += N_shard

print("Total vectors indexed:", index_gpu.ntotal)

########################################
# 5. Save IVF-PQ index and metadata
########################################

index_with_ids_final = faiss.index_gpu_to_cpu(index_gpu)
print("Saving IVF-PQ index to disk...")
faiss.write_index(index_with_ids_final, str(index_out_path))

with open(idmap_meta_out_path, "w") as f:
    json.dump(id_map_meta, f, indent=2)

print("Done.")
print("Index written to:", index_out_path)
print("ID map written to:", idmap_meta_out_path)
