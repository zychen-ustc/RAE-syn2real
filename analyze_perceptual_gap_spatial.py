"""
analyze_perceptual_gap_spatial.py

Same pipeline as analyze_perceptual_gap.py, but instead of collapsing the
64×64 spatial feature map to a single mean value per channel per image, we
treat every spatial position independently.

For relu3_3 (64×64 spatial, 256 channels) this means:
  generated : 4 000 images × 4 096 positions = 16 384 000 values / channel
  real      :   875 images × 4 096 positions =  3 584 000 values / channel

Holding all of that in RAM as float32 would require ~16 GB, so we use a
two-pass incremental histogram strategy (exactly the FRAME approach):

  Pass 1  – scan a random 10 % subset of images to estimate per-channel
            [p1, p99] range → set B bin edges.
  Pass 2  – stream all images, accumulate integer bin-count vectors.

Statistics computed per channel:
  - Normalised histograms  p_gen(b), p_real(b)
  - Log-ratio potential    λ(ξ) = log p_gen / p_real   (FRAME potential)
  - Chi-squared divergence χ² = Σ (p_gen - p_real)² / (p_gen + p_real)
  - Hellinger distance     H  = (1/√2) ||√p_gen - √p_real||₂
  - Mean and std (computed as running accumulators)

Usage
-----
  python analyze_perceptual_gap_spatial.py \
      --synth_dir   /mnt/ultracube/zec016/PixNerd/synthetic_cat_283 \
      --real_dir    /mnt/ultracube/datasets/imagenet/ILSVRC/Data/CLS-LOC/train/n02123394 \
      --layer       relu3_3 \
      --n_bins      64 \
      --out_dir     ./perceptual_gap_spatial
"""

import sys, argparse, json, csv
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
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from tqdm import tqdm


############################################################
# CONSTANTS
############################################################

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 256

VGG_LAYERS = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_3": 22,
    "relu5_3": 29,
}

# Spatial resolution after each layer at 256px input
VGG_SPATIAL = {
    "relu1_2": 256,
    "relu2_2": 128,
    "relu3_3": 64,
    "relu4_3": 32,
    "relu5_3": 16,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

VGG_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std =[0.229, 0.224, 0.225],
)


############################################################
# PREPROCESSING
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
# VGG EXTRACTOR  (returns full spatial maps, not mean)
############################################################

def build_vgg_extractor(layer_name):
    assert layer_name in VGG_LAYERS
    layer_idx = VGG_LAYERS[layer_name]
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    vgg.eval().to(DEVICE)
    for p in vgg.parameters():
        p.requires_grad_(False)
    truncated = nn.Sequential(*list(vgg.features.children())[: layer_idx + 1])
    truncated.eval().to(DEVICE)
    return truncated


@torch.no_grad()
def extract_spatial_activations(model, img_paths, batch_size=32):
    """
    Returns a generator that yields numpy arrays of shape (B*H*W, C) float32
    for each mini-batch, so callers can stream without materialising everything.
    """
    for i in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[i: i + batch_size]
        tensors = []
        valid_paths = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(vgg_preprocess(img))
                valid_paths.append(p)
            except Exception as e:
                print(f"    [skip] {p}: {e}")
        if not tensors:
            continue
        batch = torch.stack(tensors).to(DEVICE)         # (B, 3, H_in, W_in)
        feat  = model(batch)                             # (B, C, H, W)
        B, C, H, W = feat.shape
        # (B, C, H, W) → (B, H, W, C) → (B*H*W, C)
        spatial = feat.permute(0, 2, 3, 1).reshape(-1, C)
        yield spatial.cpu().float().numpy()


############################################################
# PASS 1 — estimate per-channel bin edges from a subset
############################################################

def estimate_bin_edges(model, img_paths, n_bins, sample_frac=0.1, batch_size=32):
    """
    Run a random ~10% subset of images through the model and collect
    per-channel (p1, p99) to define bin edges robustly.
    """
    n_sample = max(32, int(len(img_paths) * sample_frac))
    rng      = np.random.default_rng(42)
    subset   = rng.choice(img_paths, size=min(n_sample, len(img_paths)), replace=False).tolist()

    # accumulate min/max per channel
    ch_min = None
    ch_max = None

    for spatial in tqdm(extract_spatial_activations(model, subset, batch_size),
                        desc="  Pass 1 (bin edges)", leave=False,
                        total=(len(subset) + batch_size - 1) // batch_size):
        # spatial: (N_px, C)
        mn = spatial.min(axis=0)
        mx = spatial.max(axis=0)
        ch_min = mn if ch_min is None else np.minimum(ch_min, mn)
        ch_max = mx if ch_max is None else np.maximum(ch_max, mx)

    # build edges
    C = len(ch_min)
    edges = np.stack([
        np.linspace(ch_min[c], ch_max[c] + 1e-6, n_bins + 1)
        for c in range(C)
    ], axis=0)   # (C, n_bins+1)
    return edges


############################################################
# PASS 2 — accumulate histogram counts
############################################################

def accumulate_histograms(model, img_paths, edges, batch_size=32):
    """
    Stream all images, accumulate integer histogram counts.

    edges : (C, n_bins+1)
    returns:
      counts : (C, n_bins) int64
      n_total: total number of spatial positions processed
      ch_sum, ch_sum2: (C,) running sums for mean/std
    """
    C      = edges.shape[0]
    n_bins = edges.shape[1] - 1
    counts = np.zeros((C, n_bins), dtype=np.int64)
    ch_sum  = np.zeros(C, dtype=np.float64)
    ch_sum2 = np.zeros(C, dtype=np.float64)
    n_total = 0

    total_batches = (len(img_paths) + batch_size - 1) // batch_size
    for spatial in tqdm(extract_spatial_activations(model, img_paths, batch_size),
                        desc="  Pass 2 (histograms)", leave=False, total=total_batches):
        # spatial: (N_px, C)
        N_px = spatial.shape[0]
        n_total += N_px
        ch_sum  += spatial.sum(axis=0)
        ch_sum2 += (spatial ** 2).sum(axis=0)

        for c in range(C):
            counts[c] += np.histogram(spatial[:, c], bins=edges[c])[0]

    return counts, n_total, ch_sum, ch_sum2


############################################################
# STATISTICS from histogram counts
############################################################

def compute_channel_stats(gen_counts, real_counts,
                          gen_n, real_n,
                          gen_sum, real_sum,
                          gen_sum2, real_sum2,
                          edges, eps=1e-9):
    """
    Returns list of dicts sorted by Hellinger distance descending.
    """
    C = gen_counts.shape[0]
    rows = []
    for c in range(C):
        pg = gen_counts[c].astype(np.float64)  + eps
        pr = real_counts[c].astype(np.float64) + eps
        pg /= pg.sum();  pr /= pr.sum()

        log_ratio = np.log(pg / pr)

        # chi-squared divergence (symmetric)
        chi2 = float(((pg - pr) ** 2 / (pg + pr)).sum())

        # Hellinger distance
        hellinger = float((1 / np.sqrt(2)) * np.sqrt(((np.sqrt(pg) - np.sqrt(pr)) ** 2).sum()))

        # KL divergence  KL(gen || real)
        kl = float((pg * np.log(pg / pr)).sum())

        # mean and std from running sums
        mean_g  = float(gen_sum[c]  / gen_n)
        mean_r  = float(real_sum[c] / real_n)
        var_g   = max(0.0, float(gen_sum2[c]  / gen_n  - mean_g  ** 2))
        var_r   = max(0.0, float(real_sum2[c] / real_n - mean_r  ** 2))
        std_g   = float(np.sqrt(var_g))
        std_r   = float(np.sqrt(var_r))
        pooled  = np.sqrt((var_g + var_r) / 2) + 1e-9
        cohens_d = (mean_g - mean_r) / pooled

        rows.append({
            "channel"   : c,
            "hellinger" : hellinger,
            "chi2"      : chi2,
            "kl"        : kl,
            "cohens_d"  : cohens_d,
            "mean_gen"  : mean_g,
            "mean_real" : mean_r,
            "std_gen"   : std_g,
            "std_real"  : std_r,
        })

    rows.sort(key=lambda x: x["hellinger"], reverse=True)
    return rows


############################################################
# VISUALISATION
############################################################

def plot_frame_panels(top_stats, gen_counts, real_counts, edges,
                      out_path, n_top=20):
    n_show  = min(n_top, len(top_stats))
    n_cols  = 4
    n_pairs = 2
    n_rows  = (n_show + n_pairs - 1) // n_pairs

    fig = plt.figure(figsize=(n_cols * 3.5, n_rows * 3.2))
    outer = gridspec.GridSpec(n_rows, n_pairs, figure=fig,
                              hspace=0.60, wspace=0.38)

    eps = 1e-9
    for i, row in enumerate(top_stats[:n_show]):
        c  = row["channel"]
        pg = gen_counts[c].astype(np.float64)  + eps;  pg /= pg.sum()
        pr = real_counts[c].astype(np.float64) + eps;  pr /= pr.sum()
        logr    = np.log(pg / pr)
        centres = 0.5 * (edges[c, :-1] + edges[c, 1:])
        bw      = centres[1] - centres[0]

        r_idx = i // n_pairs
        c_idx = i  % n_pairs
        inner = gridspec.GridSpecFromSubplotSpec(1, 2,
                    subplot_spec=outer[r_idx, c_idx], wspace=0.42)
        ax_h = fig.add_subplot(inner[0])
        ax_p = fig.add_subplot(inner[1])

        # histogram
        ax_h.bar(centres, pg, width=bw * 0.45, align="center",
                 alpha=0.75, color="#e05c2e", label="gen")
        ax_h.bar(centres, pr, width=bw * 0.45, align="edge",
                 alpha=0.75, color="#2e7be0", label="real")
        ax_h.set_title(
            f"ch {c}  H={row['hellinger']:.3f}  d={row['cohens_d']:+.2f}",
            fontsize=7.5)
        ax_h.set_xlabel("activation", fontsize=6.5)
        ax_h.set_ylabel("p(bin)", fontsize=6.5)
        ax_h.tick_params(labelsize=5.5)
        if i == 0:
            ax_h.legend(fontsize=5.5)

        # FRAME potential
        colours = np.where(logr >= 0, "#e05c2e", "#2e7be0")
        ax_p.bar(centres, logr, width=bw * 0.9, color=colours, alpha=0.85)
        ax_p.axhline(0, color="k", linewidth=0.6)
        ax_p.set_title("λ(ξ) = log p_gen/p_real", fontsize=7.5)
        ax_p.set_xlabel("activation", fontsize=6.5)
        ax_p.set_ylabel("log-ratio", fontsize=6.5)
        ax_p.tick_params(labelsize=5.5)

    fig.suptitle(
        f"FRAME potentials — spatial pixels (top-{n_show} channels by Hellinger distance)\n"
        "Each bin = fraction of all spatial positions with that activation level",
        fontsize=9, y=1.01
    )
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Saved FRAME panels → {out_path}")


def plot_potential_heatmap(top_stats, gen_counts, real_counts, edges,
                           out_path, n_top=40):
    n_show = min(n_top, len(top_stats))
    n_bins = gen_counts.shape[1]
    eps    = 1e-9
    logr_matrix = np.zeros((n_show, n_bins))

    for i, row in enumerate(top_stats[:n_show]):
        c  = row["channel"]
        pg = gen_counts[c].astype(np.float64)  + eps;  pg /= pg.sum()
        pr = real_counts[c].astype(np.float64) + eps;  pr /= pr.sum()
        logr_matrix[i] = np.log(pg / pr)

    vmax = np.abs(logr_matrix).max() * 0.9
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(max(10, n_bins // 3), n_show * 0.38 + 2))
    im = ax.imshow(logr_matrix, aspect="auto", cmap="RdBu_r",
                   norm=norm, interpolation="nearest")
    ax.set_yticks(range(n_show))
    ax.set_yticklabels(
        [f"ch {r['channel']}  H={r['hellinger']:.3f}  d={r['cohens_d']:+.2f}"
         for r in top_stats[:n_show]],
        fontsize=6
    )
    ax.set_xlabel(f"Bin index (0 → {n_bins-1})", fontsize=8)
    ax.set_title(
        f"λ(ξ) heatmap — spatial pixels  (top-{n_show} channels)\n"
        "Red = over-represented in generated  |  Blue = under-represented",
        fontsize=9
    )
    plt.colorbar(im, ax=ax, label="log-ratio", fraction=0.015, pad=0.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Saved heatmap → {out_path}")


def plot_divergence_bar(stats, out_path):
    hell  = [r["hellinger"] for r in stats]
    d     = [r["cohens_d"]  for r in stats]
    cmap  = plt.cm.coolwarm
    norm  = plt.Normalize(vmin=-max(abs(v) for v in d),
                           vmax= max(abs(v) for v in d))
    cols  = [cmap(norm(v)) for v in d]

    fig, axes = plt.subplots(1, 2, figsize=(16, 4))

    axes[0].bar(range(len(hell)), hell, width=1.0, color=cols)
    axes[0].set_xlabel("Channel rank")
    axes[0].set_ylabel("Hellinger distance")
    axes[0].set_title("Hellinger distance per channel (colour = Cohen's d)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=axes[0], label="Cohen's d", fraction=0.02)

    chi2 = [r["chi2"] for r in stats]
    axes[1].bar(range(len(chi2)), chi2, width=1.0, color=cols)
    axes[1].set_xlabel("Channel rank")
    axes[1].set_ylabel("χ² divergence")
    axes[1].set_title("Chi-squared divergence per channel")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved divergence bar chart → {out_path}")


def plot_scatter(stats, out_path):
    hell = np.array([r["hellinger"] for r in stats])
    d    = np.array([r["cohens_d"]  for r in stats])
    chs  = [r["channel"] for r in stats]

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(d, hell, c=hell, cmap="viridis", s=18, alpha=0.75)
    plt.colorbar(sc, ax=ax, label="Hellinger distance")

    top_idx = np.argsort(hell)[::-1][:10]
    for i in top_idx:
        ax.annotate(str(chs[i]), (d[i], hell[i]),
                    fontsize=6, xytext=(4, 2), textcoords="offset points")

    ax.axvline(0, color="k", linewidth=0.6, linestyle="--")
    ax.set_xlabel("Cohen's d  (positive = gen > real)", fontsize=9)
    ax.set_ylabel("Hellinger distance", fontsize=9)
    ax.set_title("Per-channel discriminability (spatial pixels)\nTop-10 annotated", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved scatter → {out_path}")


############################################################
# MAIN
############################################################

def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_dir  = Path(args.synth_dir)
    real_dir   = Path(args.real_dir)
    exts       = IMAGE_EXTENSIONS

    synth_paths = sorted(str(p) for p in synth_dir.iterdir()
                         if p.suffix.lower() in exts)
    real_paths  = sorted(str(p) for p in real_dir.iterdir()
                         if p.suffix.lower() in exts)

    print(f"Generated images : {len(synth_paths)}  ({synth_dir})")
    print(f"Real images      : {len(real_paths)}   ({real_dir})")
    spatial_res = VGG_SPATIAL[args.layer]
    print(f"VGG layer        : {args.layer}  ({spatial_res}×{spatial_res} spatial)")
    print(f"Spatial samples  : gen={len(synth_paths)*spatial_res**2:,}  "
          f"real={len(real_paths)*spatial_res**2:,}")
    print(f"Bins             : {args.n_bins}\n")

    # ---- build model ----
    print("[1/4] Building VGG16 extractor...")
    model = build_vgg_extractor(args.layer)

    all_paths = synth_paths + real_paths  # combine for single pass-1

    # ---- pass 1: bin edges ----
    print("[2/4] Pass 1 — estimating bin edges from random subset...")
    edges = estimate_bin_edges(model, all_paths, args.n_bins,
                               sample_frac=0.08, batch_size=args.batch_size)
    np.save(out_dir / "bin_edges.npy", edges)

    # ---- pass 2: accumulate histograms ----
    print("[3/4] Pass 2 — accumulating histograms (generated images)...")
    gen_counts, gen_n, gen_sum, gen_sum2 = accumulate_histograms(
        model, synth_paths, edges, args.batch_size)

    print("[3/4] Pass 2 — accumulating histograms (real images)...")
    real_counts, real_n, real_sum, real_sum2 = accumulate_histograms(
        model, real_paths, edges, args.batch_size)

    np.save(out_dir / "gen_counts.npy",  gen_counts)
    np.save(out_dir / "real_counts.npy", real_counts)
    np.save(out_dir / "gen_sum.npy",     gen_sum)
    np.save(out_dir / "real_sum.npy",    real_sum)
    np.save(out_dir / "gen_sum2.npy",    gen_sum2)
    np.save(out_dir / "real_sum2.npy",   real_sum2)

    print(f"  Generated spatial samples : {gen_n:,}")
    print(f"  Real spatial samples      : {real_n:,}")

    # ---- statistics ----
    print("[4/4] Computing per-channel statistics...")
    stats = compute_channel_stats(gen_counts, real_counts,
                                  gen_n, real_n,
                                  gen_sum, real_sum,
                                  gen_sum2, real_sum2,
                                  edges)

    # save CSV
    csv_path = out_dir / "channel_stats_spatial.csv"
    fields = ["channel", "hellinger", "chi2", "kl", "cohens_d",
              "mean_gen", "mean_real", "std_gen", "std_real"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(stats)
    print(f"  Saved CSV → {csv_path}")

    # print top-20
    print(f"\n  Top-20 channels (ranked by Hellinger distance, layer={args.layer}):")
    print(f"  {'ch':>5}  {'Helling':>7}  {'χ²':>8}  {'KL':>7}  {'Cohen d':>8}  "
          f"{'mean_gen':>9}  {'mean_real':>9}")
    for r in stats[:20]:
        print(f"  {r['channel']:>5}  {r['hellinger']:>7.4f}  {r['chi2']:>8.4f}  "
              f"{r['kl']:>7.4f}  {r['cohens_d']:>+8.3f}  "
              f"{r['mean_gen']:>9.4f}  {r['mean_real']:>9.4f}")

    # plots
    plot_frame_panels(stats, gen_counts, real_counts, edges,
                      out_dir / f"frame_potentials_spatial_{args.n_bins}bins.png",
                      n_top=args.n_top)
    plot_potential_heatmap(stats, gen_counts, real_counts, edges,
                           out_dir / f"potential_heatmap_spatial_{args.n_bins}bins.png",
                           n_top=min(args.n_top * 2, len(stats)))
    plot_divergence_bar(stats, out_dir / "divergence_bar_spatial.png")
    plot_scatter(stats, out_dir / "scatter_spatial.png")

    print(f"\nDone. All outputs → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth_dir",  type=str,
                        default="/mnt/ultracube/zec016/PixNerd/synthetic_cat_283")
    parser.add_argument("--real_dir",   type=str,
                        default="/mnt/ultracube/datasets/imagenet/ILSVRC/Data/CLS-LOC/train/n02123394")
    parser.add_argument("--layer",      type=str, default="relu3_3",
                        choices=list(VGG_LAYERS))
    parser.add_argument("--n_bins",     type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_top",      type=int, default=20)
    parser.add_argument("--out_dir",    type=str,
                        default="/mnt/ultracube/zec016/RAE/perceptual_gap_spatial")
    args = parser.parse_args()
    main(args)
