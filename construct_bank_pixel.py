import os
import sys
sys.path.append("/mnt/ultracube/zec016/RAE/src")
import torch
import torch.nn.functional as F
import faiss
import numpy as np
from torchvision import transforms
from utils.model_utils import instantiate_from_config
from pathlib import Path
from utils.train_utils import parse_configs
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms
from tqdm import tqdm
import json
import torch.distributed as dist

def load_image(image_path: Path) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    tensor = transforms.ToTensor()(image).unsqueeze(0)  # (1, C, H, W)
    return tensor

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

class ImageFolderWithPaths(ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)

        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, target, path


def extract_patch_feats(latent_bchw: torch.Tensor):
    latent_perm = latent_bchw.permute(0, 2, 3, 1).contiguous()
    B, H, W, C = latent_perm.shape
    feats_np = latent_perm.reshape(-1, C).detach().cpu().to(torch.float32).numpy()
    return feats_np, B, H, W


def main():

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    dist.init_process_group(
        backend="nccl",
        init_method="env://"
    )
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    print(f"Rank {rank} is using device {device}")
    print(f"World size is {world_size}")

    config_path = "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"

    rae_config, model_config, transport_config, sampler_config, guidance_config, misc, _ = parse_configs(config_path)
    rae = instantiate_from_config(rae_config).to(device)
    rae.eval()

    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, 256)),
        # transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    dataset = ImageFolderWithPaths("/mnt/ultracube/datasets/imagenet/ILSVRC/Data/CLS-LOC/train/", transform=transform)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=42,
    )
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        sampler=sampler,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
    )

    shard_feats_list = []
    shard_meta_list = [] 

    total = 0
    SHARD_BATCHES = 100
    out_dir = Path("/mnt/ultracube/zec016/RAE/imagenet_rae_bank_pixel_norandom/")
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch_idx, batch_data in tqdm(enumerate(loader), disable=(rank != 0)):
            images = batch_data[0].to(device)
            labels = batch_data[1].to(device)
            paths = batch_data[2]
            
            # latent = rae.encode(images)
            # Create pixel latent: from images (B, 3, 256, 256) to (B, 768, 16, 16)
            patches = F.unfold(images, kernel_size=16, stride=16)
            latent = patches.reshape(patches.shape[0], patches.shape[1], 16, 16)

            # recon = rae.decode(latent).clamp(0.0, 1.0)
            # recon_cat = torch.cat([recon, images], dim=-1)
            # for in_batch_idx in range(len(images)):
                # Image.fromarray((recon_cat[in_batch_idx].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)).save(f"recon_{in_batch_idx:05d}.png")        

            feats_np, B, H, W = extract_patch_feats(latent)

            meta_batch = []
            for b in range(B):
                img_path = paths[b]
                for p_idx in range(H):
                    for q_idx in range(W):
                        meta_batch.append({
                            "img_path": img_path,
                            "y": int(p_idx),
                            "x": int(q_idx),
                        })

            shard_feats_list.append(feats_np)
            shard_meta_list.extend(meta_batch)
        
            shard_id = total + rank
            if (batch_idx + 1) % SHARD_BATCHES == 0:
                feats_block = np.concatenate(shard_feats_list, axis=0)
                feats_block_fp16 = feats_block.astype(np.float16)

                # write feats
                feats_path = out_dir / f"feats_shard_{shard_id:05d}.npy"
                np.save(feats_path, feats_block_fp16)

                # write metadata as jsonl
                meta_path = out_dir / f"meta_shard_{shard_id:05d}.jsonl"
                with open(meta_path, "w") as f:
                    for rec in shard_meta_list:
                        f.write(json.dumps(rec) + "\n")

                print(f"[shard {shard_id}] wrote {feats_block_fp16.shape[0]} patches")

                # reset for next shard
                total += world_size
                shard_feats_list = []
                shard_meta_list = []

        if len(shard_feats_list) > 0:
            shard_id = total + rank
            feats_block = np.concatenate(shard_feats_list, axis=0)
            feats_block_fp16 = feats_block.astype(np.float16)

            feats_path = out_dir / f"feats_shard_{shard_id:05d}.npy"
            np.save(feats_path, feats_block_fp16)

            meta_path = out_dir / f"meta_shard_{shard_id:05d}.jsonl"
            with open(meta_path, "w") as f:
                for rec in shard_meta_list:
                    f.write(json.dumps(rec) + "\n")

            print(f"[shard {shard_id}] wrote {feats_block_fp16.shape[0]} patches")

            total += world_size
            shard_feats_list = []
            shard_meta_list = []

    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()