import os
import sys
sys.path.append("/mnt/ultracube/zec016/RAE/src")  # so we can import RAE code

import json
import math
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import faiss
from tqdm import tqdm

from utils.model_utils import instantiate_from_config
from utils.train_utils import parse_configs


############################################
# CONFIG
############################################

# BANK_DIR = Path("/mnt/ultracube/zec016/RAE/imagenet_rae_bank_pixel_norandom/")
BANK_DIR = Path("/mnt/ultracube/zec016/RAE/pixel_based/")
FAISS_INDEX_PATH = BANK_DIR / "faiss_index.ivfpq.index"
IDMAP_META_PATH = BANK_DIR / "id_map_meta.json"

RAE_CONFIG_PATH = "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PATCH_SIZE = 16
IMG_SIZE = 256
GRID_SIZE = IMG_SIZE // PATCH_SIZE  # 16
FEAT_DIM = 768  # latent dim per spatial cell


############################################
# IMAGE PREPROCESS (must match bank construction)
############################################

def center_crop_arr(pil_image, image_size):
    # Same function you used before
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


preprocess = transforms.Compose([
    transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, IMG_SIZE)),
    transforms.ToTensor(),  # gives float32 in [0,1], shape [3,256,256]
])


############################################
# RAE ENCODER UTILS
############################################

def load_rae_encoder(config_path: str, device: str):
    rae_config, model_config, transport_config, sampler_config, guidance_config, misc, _ = parse_configs(config_path)
    rae = instantiate_from_config(rae_config).to(device)
    rae.eval()
    for p in rae.parameters():
        p.requires_grad_(False)
    return rae

def img_to_patch_feats(rae, img_path: Path, device: str):
    """
    img_path -> tensor [1,3,256,256] -> rae.encode -> latent [1,768,16,16]
    returns feats [256, 768] float32 numpy
    """
    pil_img = Image.open(img_path).convert("RGB")
    img_tensor = preprocess(pil_img).unsqueeze(0).to(device)  # [1,3,256,256]

    # with torch.no_grad():
        # latent = rae.encode(img_tensor)  # [1,768,16,16]
    patches = F.unfold(img_tensor, kernel_size=16, stride=16)
    latent = patches.reshape(patches.shape[0], patches.shape[1], 16, 16)

    # latent[0] -> [768,16,16]
    # permute to [16,16,768] -> reshape to [256,768]
    latent_perm = latent[0].permute(1, 2, 0).contiguous()  # [16,16,768]
    patch_feats = latent_perm.view(-1, FEAT_DIM)  # [256,768]

    return patch_feats.detach().cpu().to(torch.float32).numpy()


############################################
# ID MAP RESOLUTION
############################################

def load_id_map_meta(path: Path):
    """
    id_map_meta.json looks like:
    [
      {"shard": "00000", "start": 0, "count": 123456},
      {"shard": "00001", "start": 123456, "count": 111111},
      ...
    ]
    We'll sort by "start" and binary search.
    """
    with open(path, "r") as f:
        meta = json.load(f)
    # sort by start just in case
    meta.sort(key=lambda x: x["start"])
    return meta

def global_id_to_shard_row(global_id: int, id_map_meta: List[Dict]) -> Tuple[str, int]:
    """
    Given a global patch ID from FAISS,
    return (shard_id, local_row_idx_in_that_shard)
    """
    # binary search on "start" <= global_id < start+count
    lo, hi = 0, len(id_map_meta) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        start = id_map_meta[mid]["start"]
        count = id_map_meta[mid]["count"]
        end = start + count
        if global_id < start:
            hi = mid - 1
        elif global_id >= end:
            lo = mid + 1
        else:
            # found it
            row = global_id - start
            shard_id = id_map_meta[mid]["shard"]
            return shard_id, row
    raise ValueError(f"global_id {global_id} not found in id_map_meta")


############################################
# METADATA LOOKUP FOR A ROW IN A SHARD
############################################

def load_meta_row(shard_id: str, row_idx: int) -> Dict:
    """
    meta_shard_{shard_id}.jsonl stores one JSON record per line:
      {"img_path": "...", "y": int, "x": int}
    We need the 'row_idx'-th line.
    """
    meta_path = BANK_DIR / f"meta_shard_{shard_id}.jsonl"

    # naive approach: iterate lines until row_idx
    # This is fine for prototyping. You can cache if you want speed.
    with open(meta_path, "r") as f:
        for i, line in enumerate(f):
            if i == row_idx:
                return json.loads(line)

    raise IndexError(f"Row {row_idx} out of range in shard {shard_id}")


############################################
# PATCH EXTRACTION FROM SOURCE IMAGE
############################################

def extract_patch_from_source(img_path: str, y: int, x: int) -> torch.Tensor:
    """
    Reload the original source image from disk,
    apply SAME preprocess (center_crop_arr + ToTensor, no flip),
    then take the (y,x) 16x16 patch.

    Returns uint8 tensor [3,16,16].
    """
    pil_img = Image.open(img_path).convert("RGB")
    img_tensor = preprocess(pil_img)  # [3,256,256] float32 [0,1]

    y0 = y * PATCH_SIZE
    x0 = x * PATCH_SIZE
    patch = img_tensor[:, y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE]  # [3,16,16] float32

    patch_uint8 = (patch * 255.0).round().clamp(0, 255).to(torch.uint8)
    return patch_uint8


############################################
# MOSAIC RECONSTRUCTION
############################################

def rebuild_image_from_index(
    rae,
    query_img_path: Path,
    index_with_ids,
    id_map_meta: List[Dict],
    nprobe: int = 16
):
    """
    1. Encode the query image into 256 patch features.
    2. For each patch feature, run FAISS search(k=1).
    3. Map ID -> (shard,row) -> (img_path,y,x).
    4. Load that donor patch from disk.
    5. Stitch into an output mosaic [3,256,256] uint8.
    """

    # Step 1: get 256x768 patch descriptor matrix
    query_feats = img_to_patch_feats(rae, query_img_path, DEVICE)  # [256,768] float32 np

    # Step 2: FAISS search for each patch
    # We'll just do them all at once: index.search expects [Nquery, dim]
    # Make sure dim matches.
    assert query_feats.shape[1] == FEAT_DIM

    # set nprobe if IVF-based
    # index_with_ids is IndexIDMap2, actual IVF-PQ is index_with_ids.index
    if hasattr(index_with_ids, "index") and hasattr(index_with_ids.index, "nprobe"):
        index_with_ids.index.nprobe = nprobe

    D, I = index_with_ids.search(query_feats.astype(np.float32), k=1)
    # I: [256, 1] global IDs of nearest neighbors

    # Step 3+4+5: reconstruct mosaic
    out_img = torch.zeros(3, IMG_SIZE, IMG_SIZE, dtype=torch.uint8)
    
    for patch_idx in tqdm(range(GRID_SIZE * GRID_SIZE), desc="Rebuilding mosaic"):
        nn_id = int(I[patch_idx, 0])

        # map global id -> which shard and which row in that shard
        shard_id, local_row = global_id_to_shard_row(nn_id, id_map_meta)

        # read metadata line from that shard
        rec = load_meta_row(shard_id, local_row)
        src_img_path = rec["img_path"]
        y_coord = int(rec["y"])
        x_coord = int(rec["x"])

        # load donor patch from the source image
        donor_patch = extract_patch_from_source(src_img_path, y_coord, x_coord)
        # donor_patch: [3,16,16] uint8

        # place in output canvas
        grid_y = patch_idx // GRID_SIZE
        grid_x = patch_idx % GRID_SIZE
        y0 = grid_y * PATCH_SIZE
        x0 = grid_x * PATCH_SIZE
        out_img[:, y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE] = donor_patch

    return out_img  # [3,256,256] uint8


############################################
# MAIN ENTRY
############################################

def main(query_img_path_str: str, out_path_str: str = None):
    query_img_path = Path(query_img_path_str)
    assert query_img_path.exists(), f"Input image not found: {query_img_path}"

    # 1. Load RAE encoder (for feature extraction)
    print("Loading RAE encoder...")
    rae = load_rae_encoder(RAE_CONFIG_PATH, DEVICE)

    # 2. Load FAISS index
    print("Loading FAISS index from disk...")
    index_with_ids = faiss.read_index(str(FAISS_INDEX_PATH))
    # We assume this is the same IndexIDMap2(IndexIVFPQ) you wrote before.

    # 3. Load ID map metadata
    print("Loading ID map metadata...")
    id_map_meta = load_id_map_meta(IDMAP_META_PATH)

    # 4. Rebuild mosaic
    print("Running retrieval + mosaic...")
    mosaic_uint8 = rebuild_image_from_index(
        rae,
        query_img_path,
        index_with_ids,
        id_map_meta,
        nprobe=16,  # you can tune this
    )

    # 5. Save result
    if out_path_str is None:
        out_path = query_img_path.with_name(query_img_path.stem + "_pixel_retrieval2.png")
    else:
        out_path = Path(out_path_str)

    Image.fromarray(
        mosaic_uint8.permute(1, 2, 0).cpu().numpy()
    ).save(out_path)

    print(f"Saved retrieval mosaic to {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("Patch-level retrieval mosaic builder")
    parser.add_argument("image_path", type=str, help="Path to input image (256x256 or will be center-cropped/scaled to 256)")
    parser.add_argument("--out", type=str, default=None, help="Where to write the mosaic .png")
    args = parser.parse_args()

    main(args.image_path, args.out)
