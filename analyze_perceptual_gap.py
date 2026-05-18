"""
analyze_perceptual_gap.py

Pipeline:
  1. Load all generated images from SYNTH_DIR and all real images from REAL_DIR.
  2. Load VGG16 (pretrained, standard perceptual-loss network) and hook into
     a chosen conv layer.
  3. Run both image sets through VGG16; collect per-channel spatial-mean
     activations → one vector per image per channel.
  4. Per channel, run a two-sample KS test + compute Cohen's d.
  5. Rank channels by KS statistic, save a CSV, and produce:
       - most_distinct_<layer>.png     — top-N highest-KS channels
       - most_similar_<layer>.png      — top-N lowest-KS channels
       - distinct_vs_similar_<layer>.png — side-by-side comparison

Usage
-----
  python analyze_perceptual_gap.py \
      --synth_dir /mnt/ultracube/zec016/PixNerd/synthetic_cat_283 \
      --real_dir  /mnt/ultracube/datasets/imagenet/ILSVRC/Data/CLS-LOC/train/n02123394 \
      --layer relu3_3 \
      --out_dir ./perceptual_gap_results
"""

import sys, argparse, csv
from pathlib import Path

sys.path.append("/mnt/ultracube/zec016/RAE/src")

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from tqdm import tqdm


############################################################
# CONSTANTS / DEFAULTS
############################################################

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 256
RAE_FEAT_DIM     = 768

# VGG16 layer name → index in model.features
VGG_LAYERS = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_3": 22,
    "relu5_3": 29,
}

# ImageNet normalisation used by VGG16
VGG_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std =[0.229, 0.224, 0.225],
)


############################################################
# IMAGE PREPROCESSING
############################################################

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
    cy = (arr.shape[0] - image_size) // 2
    cx = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[cy: cy + image_size, cx: cx + image_size])


vgg_preprocess = transforms.Compose([
    transforms.Lambda(lambda img: center_crop_arr(img, IMG_SIZE)),
    transforms.ToTensor(),
    VGG_NORMALIZE,
])


############################################################
# VGG16 ACTIVATION EXTRACTOR
############################################################

class ActivationHook:
    def __init__(self):
        self.feat = None

    def __call__(self, module, input, output):
        self.feat = output.detach()


def build_vgg_extractor(layer_name):
    """
    Returns (model_truncated, hook_handle, hook_obj).
    We truncate model.features right after the target layer to save compute.
    """
    assert layer_name in VGG_LAYERS, f"Unknown layer {layer_name}. Choose from {list(VGG_LAYERS)}"
    layer_idx = VGG_LAYERS[layer_name]

    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    vgg.eval()
    vgg.to(DEVICE)
    for p in vgg.parameters():
        p.requires_grad_(False)

    # truncate at the target layer to avoid wasted compute
    truncated = nn.Sequential(*list(vgg.features.children())[: layer_idx + 1])
    truncated.eval().to(DEVICE)

    hook_obj    = ActivationHook()
    hook_handle = truncated[-1].register_forward_hook(hook_obj)
    return truncated, hook_handle, hook_obj


@torch.no_grad()
def extract_channel_means(model, img_paths, device, batch_size=64):
    """
    Forward all images through `model`.
    Returns (N, C) float32 numpy array: spatial-mean activation per channel per image.
    """
    all_means = []
    for i in tqdm(range(0, len(img_paths), batch_size), desc="  VGG forward", leave=False):
        batch_paths = img_paths[i: i + batch_size]
        tensors = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(vgg_preprocess(img))
            except Exception as e:
                print(f"    [skip] {p}: {e}")
        if not tensors:
            continue
        batch = torch.stack(tensors).to(device)         # [B, 3, H, W]
        feat  = model(batch)                             # [B, C, h, w]
        means = feat.mean(dim=(2, 3))                    # [B, C]
        all_means.append(means.cpu().float().numpy())
    return np.concatenate(all_means, axis=0)             # [N, C]


############################################################
# STATISTICAL ANALYSIS
############################################################

def channel_statistics(gen_acts, real_acts):
    """
    gen_acts:  (N_gen,  C) float32
    real_acts: (N_real, C) float32

    Returns list of dicts, one per channel, sorted by KS statistic descending.
    """
    C = gen_acts.shape[1]
    rows = []
    for c in tqdm(range(C), desc="  KS tests", leave=False):
        g = gen_acts[:, c]
        r = real_acts[:, c]
        ks_stat, ks_p = ks_2samp(g, r)
        mean_g, std_g = float(g.mean()), float(g.std())
        mean_r, std_r = float(r.mean()), float(r.std())
        pooled_std = np.sqrt((std_g ** 2 + std_r ** 2) / 2) + 1e-9
        cohens_d   = (mean_g - mean_r) / pooled_std
        rows.append({
            "channel"   : c,
            "ks_stat"   : ks_stat,
            "ks_p"      : ks_p,
            "mean_gen"  : mean_g,
            "mean_real" : mean_r,
            "std_gen"   : std_g,
            "std_real"  : std_r,
            "cohens_d"  : cohens_d,
        })
    rows.sort(key=lambda x: x["ks_stat"], reverse=True)
    return rows


############################################################
# VISUALISATION
############################################################

def _channel_hist_ax(ax, row, gen_acts, real_acts, n_bins=40):
    """Draw overlapping histograms on a given axes."""
    c  = row["channel"]
    g  = gen_acts[:, c]
    r  = real_acts[:, c]
    lo = min(g.min(), r.min())
    hi = max(g.max(), r.max())
    bins = np.linspace(lo, hi, n_bins)
    ax.hist(g, bins=bins, alpha=0.55, color="#e05c2e", density=True, label="generated")
    ax.hist(r, bins=bins, alpha=0.55, color="#2e7be0", density=True, label="real")
    ax.set_title(
        f"ch {row['channel']}  KS={row['ks_stat']:.3f}  d={row['cohens_d']:+.2f}",
        fontsize=7.5,
    )
    ax.set_xlabel("spatial-mean activation", fontsize=6.5)
    ax.set_ylabel("density", fontsize=6.5)
    ax.tick_params(labelsize=5.5)


def plot_top_channels(stats, gen_acts, real_acts, out_path, n_top=20,
                      title="VGG channels (generated vs real)"):
    n_show = min(n_top, len(stats))
    n_cols = 4
    n_rows = (n_show + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))
    axes = np.array(axes).flatten()

    for i, row in enumerate(stats[:n_show]):
        _channel_hist_ax(axes[i], row, gen_acts, real_acts)
        if i == 0:
            axes[i].legend(fontsize=6)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved channel grid → {out_path}")


def plot_distinct_vs_similar(top_stats, bottom_stats, gen_acts, real_acts,
                             out_path, n_pairs=10):
    """
    Side-by-side comparison figure.
    Left columns = most distinct channels (high KS).
    Right columns = most similar channels (low KS).
    Each group occupies 2 columns; a thin spacer column divides them.
    """
    n = min(n_pairs, len(top_stats), len(bottom_stats))

    fig_w = 4 * 4 + 0.5
    fig_h = n * 3.2
    fig = plt.figure(figsize=(fig_w, fig_h))

    outer = plt.GridSpec(1, 3, figure=fig,
                         width_ratios=[2, 0.06, 2], wspace=0.05)
    left_gs  = outer[0].subgridspec(n, 2, hspace=0.65, wspace=0.42)
    right_gs = outer[2].subgridspec(n, 2, hspace=0.65, wspace=0.42)

    for row_i in range(n):
        for col_i in range(2):
            idx = row_i * 2 + col_i
            # left: most distinct
            if idx < len(top_stats):
                ax = fig.add_subplot(left_gs[row_i, col_i])
                _channel_hist_ax(ax, top_stats[idx], gen_acts, real_acts)
                if row_i == 0 and col_i == 0:
                    ax.legend(fontsize=5.5)
            # right: most similar
            if idx < len(bottom_stats):
                ax = fig.add_subplot(right_gs[row_i, col_i])
                _channel_hist_ax(ax, bottom_stats[idx], gen_acts, real_acts)

    fig.text(0.25, 1.003,
             "◀  MOST DISTINCT  (high KS — generated ≠ real)",
             ha="center", va="bottom", fontsize=11,
             color="#c0392b", fontweight="bold")
    fig.text(0.75, 1.003,
             "MOST SIMILAR  (low KS — generated ≈ real)  ▶",
             ha="center", va="bottom", fontsize=11,
             color="#2980b9", fontweight="bold")

    ax_div = fig.add_subplot(outer[1])
    ax_div.axvline(0.5, color="#aaa", linewidth=1.5)
    ax_div.set_axis_off()

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved distinct-vs-similar comparison → {out_path}")


def plot_ks_bar(stats, out_path):
    ks_vals = [r["ks_stat"] for r in stats]
    ch_ids  = [r["channel"] for r in stats]
    fig, ax = plt.subplots(figsize=(max(10, len(ks_vals) // 8), 4))
    ax.bar(range(len(ks_vals)), ks_vals, width=1.0, color="#555")
    ax.set_xlabel("channel rank (most → least discriminative)")
    ax.set_ylabel("KS statistic")
    ax.set_title("Per-channel KS statistic: generated vs real")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved KS bar chart → {out_path}")




############################################################
# MAIN
############################################################

def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    synth_paths = sorted(p for p in Path(args.synth_dir).iterdir()
                         if p.suffix.lower() in exts)
    real_paths  = sorted(p for p in Path(args.real_dir).iterdir()
                         if p.suffix.lower() in exts)

    print(f"Generated images : {len(synth_paths)}  ({args.synth_dir})")
    print(f"Real images      : {len(real_paths)}   ({args.real_dir})")

    # --------------------------------------------------------
    # STEP 1: build VGG extractor
    # --------------------------------------------------------
    print(f"\n[1/3] Building VGG16 extractor at layer '{args.layer}'...")
    vgg_model, hook_handle, _ = build_vgg_extractor(args.layer)

    # --------------------------------------------------------
    # STEP 2: extract per-channel spatial-mean activations
    # --------------------------------------------------------
    print("[2/3] Extracting VGG activations for generated images...")
    gen_acts = extract_channel_means(vgg_model, [str(p) for p in synth_paths], DEVICE)
    print(f"  Generated activations: {gen_acts.shape}")

    print("[3/4] Extracting VGG activations for real images...")
    real_acts = extract_channel_means(vgg_model, [str(p) for p in real_paths], DEVICE)
    print(f"  Real activations: {real_acts.shape}")

    hook_handle.remove()
    del vgg_model; torch.cuda.empty_cache()

    # save raw activations for later use
    np.save(out_dir / "gen_acts.npy",  gen_acts)
    np.save(out_dir / "real_acts.npy", real_acts)

    # --------------------------------------------------------
    # STEP 3: statistical analysis + visualisation
    # --------------------------------------------------------
    print("\n[3/3] Running per-channel KS tests...")
    stats = channel_statistics(gen_acts, real_acts)

    # print summary tables
    n_show = 20
    print(f"\n  Top-{n_show} MOST discriminative channels (layer={args.layer}):")
    print(f"  {'ch':>5}  {'KS':>6}  {'p-val':>9}  {'Cohen d':>8}  {'mean_gen':>9}  {'mean_real':>9}")
    for r in stats[:n_show]:
        print(f"  {r['channel']:>5}  {r['ks_stat']:>6.4f}  "
              f"{r['ks_p']:>9.2e}  {r['cohens_d']:>+8.3f}  "
              f"{r['mean_gen']:>9.4f}  {r['mean_real']:>9.4f}")

    print(f"\n  Top-{n_show} MOST SIMILAR channels (layer={args.layer}):")
    for r in stats[-n_show:]:
        print(f"  {r['channel']:>5}  {r['ks_stat']:>6.4f}  "
              f"{r['ks_p']:>9.2e}  {r['cohens_d']:>+8.3f}  "
              f"{r['mean_gen']:>9.4f}  {r['mean_real']:>9.4f}")

    # save CSV
    csv_path = out_dir / "channel_stats.csv"
    fieldnames = ["channel", "ks_stat", "ks_p", "cohens_d",
                  "mean_gen", "mean_real", "std_gen", "std_real"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stats)
    print(f"\n  Saved full stats CSV → {csv_path}")

    n = args.n_top_plot
    top_stats    = stats[:n]
    bottom_stats = stats[-n:][::-1]   # least discriminative first

    # individual grids (most distinct / most similar)
    plot_top_channels(top_stats, gen_acts, real_acts,
                      out_dir / f"most_distinct_{args.layer}.png",
                      n_top=n, title="Most DISTINCT channels (high KS)")
    plot_top_channels(bottom_stats, gen_acts, real_acts,
                      out_dir / f"most_similar_{args.layer}.png",
                      n_top=n, title="Most SIMILAR channels (low KS)")

    # combined side-by-side comparison figure
    plot_distinct_vs_similar(top_stats, bottom_stats, gen_acts, real_acts,
                             out_dir / f"distinct_vs_similar_{args.layer}.png",
                             n_pairs=args.n_top_plot)

    plot_ks_bar(stats, out_dir / f"ks_bar_{args.layer}.png")

    print("\nDone. Results in:", out_dir)


############################################################
# CLI
############################################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth_dir", type=str,
                        default="/mnt/ultracube/zec016/PixNerd/synthetic_cat_283")
    parser.add_argument("--real_dir",  type=str,
                        default="/mnt/ultracube/datasets/imagenet/ILSVRC/Data/CLS-LOC/train/n02123394",
                        help="Folder of real images to compare against (all images used)")
    parser.add_argument("--layer",     type=str, default="relu3_3",
                        choices=list(VGG_LAYERS),
                        help="VGG16 layer to analyse")
    parser.add_argument("--out_dir",   type=str,
                        default="/mnt/ultracube/zec016/RAE/perceptual_gap_results")
    parser.add_argument("--n_top_plot", type=int, default=10,
                        help="How many channels per side in the distinct-vs-similar figure")
    args = parser.parse_args()
    main(args)
