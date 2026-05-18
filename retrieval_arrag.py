import os
import sys
sys.path.append("/mnt/ultracube/zec016/RAE/src")  # so we can import RAE code
sys.path.append("/mnt/ultracube/zec016/AR-RAG/arrag/Janus")  # so we can import Janus code

import json
import math
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

import torchvision
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import faiss
from tqdm import tqdm

sys.path.append("/mnt/ultracube/zec016/AR-RAG/arrag")
from janus.models.vq_model import VQ_models
from retrieve.retrieve_L  import FaissRetrieverAllIndexes


############################################
# MAIN ENTRY
############################################

def main(query_img_path_str: str, out_path_str: str = None):

    retriever = FaissRetrieverAllIndexes(
        base_path="/mnt/ultracube/zec016/AR-RAG/data/retriever/index_L",
        dim=32,
        top_k=2048,
        use_gpu=True,
        dim_vocab=16384,
        nprobe=4096,
        device_id=[0,],
    )


    device = "cuda" if torch.cuda.is_available() else "cpu"
    vq_model = VQ_models['VQ-16'](codebook_size=16384, codebook_embed_dim=8)
    checkpoint = torch.load(
        "/mnt/ultracube/zec016/AR-RAG/arrag/Janus/janus/vq_ds16_t2i.pt",
        map_location="cpu"
    )
    vq_model.load_state_dict(checkpoint["model"])
    del checkpoint
    vq_model.to(device)
    vq_model.eval()

    query_img_path = Path(query_img_path_str)
    assert query_img_path.exists(), f"Input image not found: {query_img_path}"

    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(384),
        torchvision.transforms.CenterCrop(384),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    query_img = transform(Image.open(query_img_path)).unsqueeze(0).to(device)

    with torch.no_grad():
        _, _, info, embedding_8 = vq_model.encode(query_img, build_retriever=True)

    codes = info[2].reshape(query_img.size(0), -1).cpu().numpy()
    embeddings = embedding_8.reshape(query_img.size(0), -1, 8).cpu().numpy()
    retrieved_codes = info[2].clone()
    codes_2d = info[2].clone().reshape(24, 24)

    for i in range(embedding_8.shape[1]):
        for j in range(embedding_8.shape[2]):
            new_tokens_L = embedding_8[:, i, j].repeat(4, 1).detach().cpu().numpy()
            # torch.cat([embedding_8[0, i-1, j-1:j+2, :], embedding_8[0, i, j-1:j, :]], dim=0).detach().cpu().numpy()
            final_distances, final_codes_t = retriever.search(new_tokens_L,unique=True)
            distances = final_distances.to(device).squeeze()
            if len(distances.shape) == 0:
                distances = distances.unsqueeze(0)
            retrieved_codes[i * 24 + j] = final_codes_t[0].squeeze()

    # for i in range(embedding_8.shape[1]):
    #     for j in range(embedding_8.shape[2]):
    #         retrieved_codes[i * 24 + j] = codes_2d[i, j]
    
    # reconstructed = vq_model.decode_code(code_b = info[2].reshape(query_img.size(0), -1), shape=[query_img.size(0), 8, 24, 24], channel_first=True,)
    reconstructed = vq_model.decode_code(code_b = retrieved_codes[None], shape=[query_img.size(0), 8, 24, 24], channel_first=True,)
    reconstructed = (reconstructed + 1) * 127.5
    Image.fromarray(reconstructed[0].clamp(0, 255).detach().cpu().numpy().transpose(1, 2, 0).astype(np.uint8)).save("temp.png")
    breakpoint()
    print("Done")
    '''# Reconstruction with the retrieved codes
    reconstructed = vq_model.decode(embedding_8.permute(0, 3, 1, 2))
    reconstructed = (reconstructed + 1) * 127.5
    Image.fromarray(reconstructed[0].clamp(0, 255).detach().cpu().numpy().transpose(1, 2, 0).astype(np.uint8)).save("temp.png")'''

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("Patch-level retrieval mosaic builder")
    parser.add_argument("image_path", type=str, help="Path to input image (256x256 or will be center-cropped/scaled to 256)")
    parser.add_argument("--out", type=str, default=None, help="Where to write the mosaic .png")
    args = parser.parse_args()

    main(args.image_path, args.out)
