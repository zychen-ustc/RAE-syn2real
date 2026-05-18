import sys
sys.path.append("/mnt/ultracube/zec016/RAE/src")

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from PIL import Image
from torchvision import transforms
import faiss

from utils.model_utils import instantiate_from_config
from utils.train_utils import parse_configs


############################################
# CONFIG
############################################

BANK_DIR        = Path("/mnt/ultracube/zec016/RAE/imagenet_rae_bank_fullimage_n02123394")
FAISS_INDEX_PATH = BANK_DIR / "faiss_index.ivfpq.index"
IDMAP_META_PATH  = BANK_DIR / "id_map_meta.json"

RAE_CONFIG_PATH = "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 256
FEAT_DIM = 768
TOP_K    = 8        # number of nearest neighbors to retrieve
NPROBE   = 16       # IVF nprobe (tune for speed/accuracy)


############################################
# IMAGE PREPROCESS
############################################

def center_crop_arr(pil_image, image_size):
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
    transforms.Lambda(lambda img: center_crop_arr(img, IMG_SIZE)),
    transforms.ToTensor(),
])


############################################
# RAE ENCODER
############################################

def load_rae(config_path: str, device: str):
    rae_config, *_ = parse_configs(config_path)
    rae = instantiate_from_config(rae_config).to(device)
    rae.eval()
    for p in rae.parameters():
        p.requires_grad_(False)
    return rae


def encode_image(rae, img_path: Path, device: str) -> np.ndarray:
    """Returns a (1, FEAT_DIM) float32 numpy array — the spatially-averaged RAE latent."""
    pil_img = Image.open(img_path).convert("RGB")
    tensor = preprocess(pil_img).unsqueeze(0).to(device)   # [1, 3, 256, 256]
    with torch.no_grad():
        latent = rae.encode(tensor)                         # [1, 768, H, W]
    feat = latent.mean(dim=(2, 3))                          # [1, 768]
    return feat.detach().cpu().to(torch.float32).numpy()


############################################
# ID MAP + METADATA LOOKUP
############################################

def load_id_map_meta(path: Path) -> List[Dict]:
    with open(path) as f:
        meta = json.load(f)
    meta.sort(key=lambda x: x["start"])
    return meta


def global_id_to_shard_row(global_id: int, id_map_meta: List[Dict]) -> Tuple[str, int]:
    lo, hi = 0, len(id_map_meta) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        start = id_map_meta[mid]["start"]
        end   = start + id_map_meta[mid]["count"]
        if global_id < start:
            hi = mid - 1
        elif global_id >= end:
            lo = mid + 1
        else:
            return id_map_meta[mid]["shard"], global_id - start
    raise ValueError(f"global_id {global_id} not found in id_map_meta")


def load_meta_row(shard_id: str, row_idx: int) -> Dict:
    meta_path = BANK_DIR / f"meta_shard_{shard_id}.jsonl"
    with open(meta_path) as f:
        for i, line in enumerate(f):
            if i == row_idx:
                return json.loads(line)
    raise IndexError(f"Row {row_idx} out of range in shard {shard_id}")


############################################
# RETRIEVAL
############################################

def retrieve(
    rae,
    query_path: Path,
    index,
    id_map_meta: List[Dict],
    top_k: int = TOP_K,
    nprobe: int = NPROBE,
) -> List[Dict]:
    """
    Returns a list of top_k dicts, each with keys:
      img_path (str), distance (float)
    """
    query_feat = encode_image(rae, query_path, DEVICE)   # [1, FEAT_DIM]

    if hasattr(index, "index") and hasattr(index.index, "nprobe"):
        index.index.nprobe = nprobe

    D, I = index.search(query_feat, top_k)               # [1, top_k]

    results = []
    for dist, gid in zip(D[0], I[0]):
        if gid < 0:
            continue
        shard_id, row = global_id_to_shard_row(int(gid), id_map_meta)
        rec = load_meta_row(shard_id, row)
        results.append({"img_path": rec["img_path"], "distance": float(dist)})
    return results


############################################
# VISUALISATION — side-by-side grid
############################################

def save_retrieval_grid(query_path: Path, results: List[Dict], out_path: Path):
    """
    Saves a (top_k + 1) wide image:
      [ query | nn1 | nn2 | ... | nn_k ]
    Each cell is 256×256. A thin red border marks the query.
    """
    border = 4
    cell   = IMG_SIZE
    n_cols = 1 + len(results)
    w      = n_cols * cell
    h      = cell
    canvas = Image.new("RGB", (w, h), (200, 200, 200))

    def load_cell(path_str: str) -> Image.Image:
        img = Image.open(path_str).convert("RGB")
        return center_crop_arr(img, cell)

    # query (red border)
    query_img = load_cell(str(query_path))
    query_arr = np.array(query_img)
    query_arr[:border, :] = [220, 20, 20]
    query_arr[-border:, :] = [220, 20, 20]
    query_arr[:, :border] = [220, 20, 20]
    query_arr[:, -border:] = [220, 20, 20]
    canvas.paste(Image.fromarray(query_arr), (0, 0))

    # retrieved neighbours
    for col, res in enumerate(results, start=1):
        try:
            cell_img = load_cell(res["img_path"])
        except Exception:
            cell_img = Image.new("RGB", (cell, cell), (80, 80, 80))
        canvas.paste(cell_img, (col * cell, 0))

    canvas.save(out_path)
    print(f"Saved retrieval grid to {out_path}")


############################################
# MAIN
############################################

def main(query_img_path_str: str, out_path_str: str = None, top_k: int = TOP_K):
    query_path = Path(query_img_path_str)
    assert query_path.exists(), f"Query image not found: {query_path}"

    print("Loading RAE encoder...")
    rae = load_rae(RAE_CONFIG_PATH, DEVICE)

    print("Loading FAISS index...")
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    print("Loading ID map metadata...")
    id_map_meta = load_id_map_meta(IDMAP_META_PATH)

    print(f"Retrieving top-{top_k} nearest neighbours...")
    results = retrieve(rae, query_path, index, id_map_meta, top_k=top_k)

    for rank, r in enumerate(results, 1):
        print(f"  [{rank}] dist={r['distance']:.4f}  {r['img_path']}")

    if out_path_str is None:
        out_path = query_path.with_name(query_path.stem + "_retrieval_n02123394.png")
    else:
        out_path = Path(out_path_str)

    save_retrieval_grid(query_path, results, out_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("Full-image retrieval from n02123394 bank")
    parser.add_argument("image_path", type=str, help="Path to query image")
    parser.add_argument("--out",   type=str, default=None, help="Output grid .png path")
    parser.add_argument("--top_k", type=int, default=TOP_K, help="Number of neighbours")
    args = parser.parse_args()
    main(args.image_path, args.out, args.top_k)
