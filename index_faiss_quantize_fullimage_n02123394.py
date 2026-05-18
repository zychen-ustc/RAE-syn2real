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

bank_dir = Path("/mnt/ultracube/zec016/RAE/imagenet_rae_bank_fullimage_n02123394")

# RAE feature dim
DIM = 768

# IVF-PQ settings
NLIST = 64              # fewer clusters since this is a single class (~1300 images)
M = 16                  # number of PQ subvectors (DIM must be divisible by M)
NBITS = 8               # bits per subvector codebook (8 -> 256 codewords each)

TRAIN_SAMPLES_PER_SHARD = 20000  # how many vectors to pull from each shard for training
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
feat_files = natsorted(feat_files)

print("Found shards:", feat_files)
print("Total shards:", len(feat_files))

########################################
# 2. First pass: build training matrix for IVF-PQ
########################################

train_samples_list = []

for shard_fname in tqdm(feat_files, desc="Sampling training data"):
    shard_path = bank_dir / shard_fname

    feats_fp16 = np.load(shard_path, mmap_mode="r")  # [N_shard, DIM], float16
    N_shard = feats_fp16.shape[0]

    if N_shard <= TRAIN_SAMPLES_PER_SHARD:
        idxs = np.arange(N_shard)
    else:
        idxs = np.random.choice(N_shard, size=TRAIN_SAMPLES_PER_SHARD, replace=False)

    subset = feats_fp16[idxs].astype(np.float32)
    train_samples_list.append(subset)

train_mat = np.concatenate(train_samples_list, axis=0)
print("Raw training set shape:", train_mat.shape)

if train_mat.shape[0] > MAX_TRAIN:
    idxs = np.random.choice(train_mat.shape[0], size=MAX_TRAIN, replace=False)
    train_mat = train_mat[idxs]
    print("Downsampled training set shape:", train_mat.shape)

########################################
# 3. Train IVF-PQ index
########################################

print("Training IVF-PQ index...")
quantizer = faiss.IndexFlatL2(DIM)
index_ivfpq = faiss.IndexIVFPQ(quantizer, DIM, NLIST, M, NBITS)
index_ivfpq.train(train_mat)
print("Training done.")

index_with_ids_cpu = faiss.IndexIDMap2(index_ivfpq)

res = faiss.StandardGpuResources()
index_gpu = faiss.index_cpu_to_gpu(res, 0, index_with_ids_cpu)

########################################
# 4. Second pass: stream all shards into the index
########################################

id_map_meta = []
next_global_id = 0

for shard_idx, shard_fname in tqdm(list(enumerate(feat_files)), desc="Adding shards to IVF-PQ index"):
    shard_path = bank_dir / shard_fname
    shard_id = shard_fname.split("feats_shard_")[1].split(".npy")[0]

    feats_fp16 = np.load(shard_path, mmap_mode="r")
    feats_f32 = feats_fp16.astype(np.float32)

    N_shard, dim = feats_f32.shape
    assert dim == DIM, f"Dim mismatch: got {dim}, expected {DIM}"

    print(f"Loading shard {shard_id}: {feats_f32.shape}")

    ids_this_shard = np.arange(
        next_global_id,
        next_global_id + N_shard,
        dtype=np.int64
    )

    index_gpu.add_with_ids(feats_f32, ids_this_shard)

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
