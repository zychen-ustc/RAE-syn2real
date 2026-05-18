"""
analyze_three_way.py

Three-way comparison of VGG channel statistics across:
  A) Real images            (n02123394 training set)
  B) Generated w/o guidance (synthetic_cat_283)       — subsampled to match C
  C) Generated w/  guidance (synthetic_cat_283_match)

Key outputs:
  three_way_channel_stats.csv
  distributions_<layer>.png         — most-distinct channels (B vs A), triple histogram
  distinct_vs_similar_<layer>.png   — most-distinct vs most-similar channels (3-way)
  legacy_distinct_vs_similar.png    — channels from the original 2-way analysis,
                                      now plotted with all three distributions
  gap_reduction_<layer>.png
  ks_comparison_<layer>.png
  improvement_scatter_<layer>.png
  mean_triple_<layer>.png

Usage
-----
  python analyze_three_way.py \
      --real_dir   /mnt/ultracube/datasets/imagenet/ILSVRC/Data/CLS-LOC/train/n02123394 \
      --gen_dir    /mnt/ultracube/zec016/PixNerd/synthetic_cat_283 \
      --guided_dir /mnt/ultracube/zec016/PixNerd/synthetic_cat_283_match \
      --layer relu3_3 \
      --out_dir  ./perceptual_gap_three_way
"""

import sys, argparse, csv, random
from pathlib import Path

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
from scipy.stats import ks_2samp
from tqdm import tqdm


############################################################
# CONFIG
############################################################

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 256
EXTS     = {".png", ".jpg", ".jpeg", ".webp"}

VGG_LAYERS = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_4": 22,
    "relu5_3": 29,
}

VGG_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std =[0.229, 0.224, 0.225],
)

COL_REAL   = "#2980b9"   # blue
COL_GEN    = "#e05c2e"   # orange-red
COL_GUIDED = "#27ae60"   # green


############################################################
# PREPROCESSING & VGG
############################################################

def center_crop_arr(pil_image, size):
    while min(*pil_image.size) >= 2 * size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    cy = (arr.shape[0] - size) // 2
    cx = (arr.shape[1] - size) // 2
    return Image.fromarray(arr[cy: cy + size, cx: cx + size])


vgg_preprocess = transforms.Compose([
    transforms.Lambda(lambda img: center_crop_arr(img, IMG_SIZE)),
    transforms.ToTensor(),
    VGG_NORMALIZE,
])


def build_vgg_extractor(layer_name):
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    model = nn.Sequential(*list(vgg.features.children())[: VGG_LAYERS[layer_name] + 1])
    model.eval().to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_channel_means(model, img_paths, batch_size=64, desc=""):
    all_means = []
    for i in tqdm(range(0, len(img_paths), batch_size), desc=f"  {desc}", leave=False):
        batch = img_paths[i: i + batch_size]
        tensors = []
        for p in batch:
            try:
                tensors.append(vgg_preprocess(Image.open(p).convert("RGB")))
            except Exception as e:
                print(f"    [skip] {p}: {e}")
        if not tensors:
            continue
        t = torch.stack(tensors).to(DEVICE)
        feat = model(t)
        all_means.append(feat.mean(dim=(2, 3)).cpu().float().numpy())
    return np.concatenate(all_means, axis=0)


############################################################
# STATISTICS
############################################################

def pairwise_ks(a, b, eps=1e-9):
    C = a.shape[1]
    ks_stats, cohens_ds = [], []
    for c in range(C):
        ks, _ = ks_2samp(a[:, c], b[:, c])
        pooled = np.sqrt((a[:, c].std()**2 + b[:, c].std()**2) / 2) + eps
        d = (a[:, c].mean() - b[:, c].mean()) / pooled
        ks_stats.append(ks)
        cohens_ds.append(d)
    return np.array(ks_stats), np.array(cohens_ds)


def compute_all_stats(real_acts, gen_acts, guided_acts):
    ks_rg,  d_rg  = pairwise_ks(real_acts, gen_acts)
    ks_rgd, d_rgd = pairwise_ks(real_acts, guided_acts)
    ks_gg,  d_gg  = pairwise_ks(gen_acts,  guided_acts)
    C = real_acts.shape[1]
    rows = []
    for c in range(C):
        rows.append({
            "channel"       : c,
            "ks_real_gen"   : float(ks_rg[c]),
            "ks_real_guided": float(ks_rgd[c]),
            "ks_gen_guided" : float(ks_gg[c]),
            "d_real_gen"    : float(d_rg[c]),
            "d_real_guided" : float(d_rgd[c]),
            "d_gen_guided"  : float(d_gg[c]),
            "gap_reduction" : float((ks_rg[c] - ks_rgd[c]) / (ks_rg[c] + 1e-9)),
            "mean_real"     : float(real_acts[:, c].mean()),
            "mean_gen"      : float(gen_acts[:, c].mean()),
            "mean_guided"   : float(guided_acts[:, c].mean()),
            "std_real"      : float(real_acts[:, c].std()),
            "std_gen"       : float(gen_acts[:, c].std()),
            "std_guided"    : float(guided_acts[:, c].std()),
        })
    rows.sort(key=lambda x: x["ks_real_gen"], reverse=True)
    return rows


############################################################
# SHARED HISTOGRAM HELPER
############################################################

def _triple_hist_ax(ax, c, real_acts, gen_acts, guided_acts,
                    title=None, n_bins=42, legend=False):
    r  = real_acts[:, c]
    g  = gen_acts[:, c]
    gd = guided_acts[:, c]
    lo = min(r.min(), g.min(), gd.min())
    hi = max(r.max(), g.max(), gd.max())
    bins = np.linspace(lo, hi, n_bins)
    ax.hist(r,  bins=bins, alpha=0.50, color=COL_REAL,   density=True, label="real")
    ax.hist(g,  bins=bins, alpha=0.50, color=COL_GEN,    density=True, label="gen (no guide)")
    ax.hist(gd, bins=bins, alpha=0.70, color=COL_GUIDED, density=True, label="gen (guided)",
            histtype="step", linewidth=1.8)
    if title:
        ax.set_title(title, fontsize=7.5)
    ax.set_xlabel("activation", fontsize=6.5)
    ax.set_ylabel("density",    fontsize=6.5)
    ax.tick_params(labelsize=5.5)
    if legend:
        ax.legend(fontsize=5.5)


############################################################
# FIGURE 1 — grid of most-distinct channels (B vs A)
############################################################

def plot_distributions(stats, real_acts, gen_acts, guided_acts, out_path, n_top=20):
    n_show = min(n_top, len(stats))
    n_cols = 4
    n_rows = (n_show + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.2))
    axes = np.array(axes).flatten()
    for i, row in enumerate(stats[:n_show]):
        c = row["channel"]
        _triple_hist_ax(
            axes[i], c, real_acts, gen_acts, guided_acts,
            title=(f"ch {c}  KS(r,g)={row['ks_real_gen']:.3f}  "
                   f"KS(r,gd)={row['ks_real_guided']:.3f}\n"
                   f"gap_red={row['gap_reduction']:+.2f}"),
            legend=(i == 0),
        )
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Most DISTINCT channels  (real vs gen-no-guidance)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved distributions grid → {out_path}")


############################################################
# FIGURE 2 — most-distinct vs most-similar (3-way, side by side)
############################################################

def plot_distinct_vs_similar(stats, real_acts, gen_acts, guided_acts,
                             out_path, n_pairs=10):
    n = min(n_pairs, len(stats) // 2)
    top_stats    = stats[:n * 2]           # most distinct
    bottom_stats = stats[-(n * 2):][::-1]  # most similar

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
                r = top_stats[idx]
                _triple_hist_ax(ax, r["channel"], real_acts, gen_acts, guided_acts,
                                title=(f"ch {r['channel']}  "
                                       f"KS={r['ks_real_gen']:.3f}\n"
                                       f"gap={r['gap_reduction']:+.2f}"),
                                legend=(row_i == 0 and col_i == 0))
            # right: most similar
            if idx < len(bottom_stats):
                ax = fig.add_subplot(right_gs[row_i, col_i])
                r = bottom_stats[idx]
                _triple_hist_ax(ax, r["channel"], real_acts, gen_acts, guided_acts,
                                title=(f"ch {r['channel']}  "
                                       f"KS={r['ks_real_gen']:.3f}\n"
                                       f"gap={r['gap_reduction']:+.2f}"))

    fig.text(0.25, 1.003,
             "◀  MOST DISTINCT  (real vs gen-no-guide)",
             ha="center", va="bottom", fontsize=11,
             color="#c0392b", fontweight="bold")
    fig.text(0.75, 1.003,
             "MOST SIMILAR  (real vs gen-no-guide)  ▶",
             ha="center", va="bottom", fontsize=11,
             color="#2980b9", fontweight="bold")
    ax_div = fig.add_subplot(outer[1])
    ax_div.axvline(0.5, color="#aaa", linewidth=1.5)
    ax_div.set_axis_off()

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved distinct-vs-similar → {out_path}")


############################################################
# FIGURE 3 — legacy 2-way channels re-plotted with 3 distributions
############################################################

def plot_legacy_channels(legacy_csv_path, real_acts, gen_acts, guided_acts,
                         three_way_stats, out_path, n_pairs=10):
    """
    Load the most-distinct / most-similar channels identified by the original
    2-way analyze_perceptual_gap.py run, and plot them with all three
    distributions so you can see what the guidance did to those specific channels.
    """
    legacy = []
    with open(legacy_csv_path) as f:
        for row in csv.DictReader(f):
            legacy.append({"channel": int(row["channel"]),
                            "ks_stat": float(row["ks_stat"]),
                            "cohens_d": float(row["cohens_d"])})
    legacy.sort(key=lambda x: x["ks_stat"], reverse=True)

    # build a lookup for three-way stats by channel
    tw_by_ch = {r["channel"]: r for r in three_way_stats}

    n = min(n_pairs, len(legacy) // 2)
    top_leg    = legacy[:n * 2]
    bottom_leg = legacy[-(n * 2):][::-1]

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
            # left: originally most distinct
            if idx < len(top_leg):
                ax = fig.add_subplot(left_gs[row_i, col_i])
                c   = top_leg[idx]["channel"]
                tw  = tw_by_ch.get(c, {})
                gap = tw.get("gap_reduction", float("nan"))
                _triple_hist_ax(ax, c, real_acts, gen_acts, guided_acts,
                                title=(f"ch {c}  KS₂={top_leg[idx]['ks_stat']:.3f}\n"
                                       f"gap={gap:+.2f}"),
                                legend=(row_i == 0 and col_i == 0))
            # right: originally most similar
            if idx < len(bottom_leg):
                ax = fig.add_subplot(right_gs[row_i, col_i])
                c   = bottom_leg[idx]["channel"]
                tw  = tw_by_ch.get(c, {})
                gap = tw.get("gap_reduction", float("nan"))
                _triple_hist_ax(ax, c, real_acts, gen_acts, guided_acts,
                                title=(f"ch {c}  KS₂={bottom_leg[idx]['ks_stat']:.3f}\n"
                                       f"gap={gap:+.2f}"))

    fig.text(0.25, 1.003,
             "◀  Originally MOST DISTINCT  (2-way analysis)",
             ha="center", va="bottom", fontsize=11,
             color="#c0392b", fontweight="bold")
    fig.text(0.75, 1.003,
             "Originally MOST SIMILAR  (2-way analysis)  ▶",
             ha="center", va="bottom", fontsize=11,
             color="#2980b9", fontweight="bold")
    ax_div = fig.add_subplot(outer[1])
    ax_div.axvline(0.5, color="#aaa", linewidth=1.5)
    ax_div.set_axis_off()

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved legacy 2-way channels (3-way view) → {out_path}")


############################################################
# FIGURE 4 — gap reduction bar chart
############################################################

def plot_gap_reduction(stats, out_path):
    gap = np.array([r["gap_reduction"] for r in stats])
    ks  = np.array([r["ks_real_gen"]   for r in stats])
    colours = [COL_GUIDED if v >= 0 else "#e74c3c" for v in gap]

    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(gap) // 5), 7),
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].bar(range(len(gap)), gap, width=1.0, color=colours)
    axes[0].axhline(0, color="k", linewidth=0.8)
    axes[0].set_ylabel("Gap reduction  (KS_noguide − KS_guided) / KS_noguide", fontsize=8)
    axes[0].set_title("Per-channel gap reduction from VGG guidance\n"
                      "Green = guided closer to real  |  Red = guidance moved further away",
                      fontsize=9)
    axes[0].set_xlim(-0.5, len(gap) - 0.5)
    axes[1].bar(range(len(ks)), ks, width=1.0, color=COL_GEN, alpha=0.7)
    axes[1].set_ylabel("KS(real, gen)", fontsize=8)
    axes[1].set_xlabel("Channel rank  (most → least distinct, real vs gen-no-guidance)", fontsize=8)
    axes[1].set_xlim(-0.5, len(ks) - 0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved gap reduction bar chart → {out_path}")


############################################################
# FIGURE 5 — grouped KS comparison bar
############################################################

def plot_ks_comparison(stats, out_path, n_top=50):
    n_show = min(n_top, len(stats))
    top = stats[:n_show]
    xs  = np.arange(n_show); bw = 0.38
    ks_rg  = [r["ks_real_gen"]    for r in top]
    ks_rgd = [r["ks_real_guided"] for r in top]
    chs    = [r["channel"]        for r in top]
    fig, ax = plt.subplots(figsize=(max(14, n_show // 2), 4))
    ax.bar(xs - bw/2, ks_rg,  bw, color=COL_GEN,    alpha=0.85, label="KS(real, gen no guide)")
    ax.bar(xs + bw/2, ks_rgd, bw, color=COL_GUIDED,  alpha=0.85, label="KS(real, guided)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"ch{c}" for c in chs], rotation=70, fontsize=5.5)
    ax.set_ylabel("KS statistic", fontsize=9)
    ax.set_title(f"KS distance to real: top-{n_show} most distinct channels\n"
                 "Lower = closer to real distribution", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved KS comparison bar chart → {out_path}")


############################################################
# FIGURE 6 — improvement scatter
############################################################

def plot_improvement_scatter(stats, out_path):
    ks_rg  = np.array([r["ks_real_gen"]    for r in stats])
    ks_rgd = np.array([r["ks_real_guided"] for r in stats])
    gap    = np.array([r["gap_reduction"]  for r in stats])
    chs    = [r["channel"] for r in stats]
    norm   = TwoSlopeNorm(vmin=gap.min(), vcenter=0.0, vmax=gap.max())
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(ks_rg, ks_rgd, c=gap, cmap="RdYlGn", norm=norm,
                    s=22, alpha=0.85, zorder=3)
    lim = max(ks_rg.max(), ks_rgd.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, label="no change")
    ax.fill_between([0, lim], [0, 0],   [0, lim],   alpha=0.05, color="green", label="improved")
    ax.fill_between([0, lim], [0, lim], [lim, lim], alpha=0.05, color="red",   label="worsened")
    plt.colorbar(sc, ax=ax, label="gap reduction", fraction=0.035)
    order = np.argsort(gap)
    for i in list(order[-10:]) + list(order[:5]):
        ax.annotate(str(chs[i]), (ks_rg[i], ks_rgd[i]),
                    fontsize=5.5, xytext=(3, 2), textcoords="offset points")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("KS(real, gen no guidance)",      fontsize=9)
    ax.set_ylabel("KS(real, gen + VGG guidance)",   fontsize=9)
    ax.set_title("Effect of VGG guidance per channel\n"
                 "Below diagonal = guidance improved alignment to real", fontsize=9)
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved improvement scatter → {out_path}")


############################################################
# FIGURE 7 — mean triple bar
############################################################

def plot_mean_triple(stats, real_acts, gen_acts, guided_acts, out_path, n_top=40):
    n_show = min(n_top, len(stats))
    top = stats[:n_show]; xs = np.arange(n_show); bw = 0.26
    m_r  = np.array([real_acts[:,   r["channel"]].mean() for r in top])
    m_g  = np.array([gen_acts[:,    r["channel"]].mean() for r in top])
    m_gd = np.array([guided_acts[:, r["channel"]].mean() for r in top])
    s_r  = np.array([real_acts[:,   r["channel"]].std()  for r in top])
    s_g  = np.array([gen_acts[:,    r["channel"]].std()  for r in top])
    s_gd = np.array([guided_acts[:, r["channel"]].std()  for r in top])
    chs  = [r["channel"] for r in top]
    fig, ax = plt.subplots(figsize=(max(14, n_show // 2), 4))
    ax.bar(xs - bw,  m_r,  bw, yerr=s_r,  capsize=2, color=COL_REAL,   alpha=0.85, label="real")
    ax.bar(xs,       m_g,  bw, yerr=s_g,  capsize=2, color=COL_GEN,    alpha=0.85, label="gen (no guide)")
    ax.bar(xs + bw,  m_gd, bw, yerr=s_gd, capsize=2, color=COL_GUIDED, alpha=0.85, label="gen (guided)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"ch{c}" for c in chs], rotation=70, fontsize=5.5)
    ax.set_ylabel("spatial-mean activation (±1σ)", fontsize=9)
    ax.set_title(f"Top-{n_show} channels: mean activations for all three groups", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved mean triple bar chart → {out_path}")


############################################################
# MAIN
############################################################

def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_paths   = sorted(str(p) for p in Path(args.real_dir).iterdir()   if p.suffix.lower() in EXTS)
    gen_paths    = sorted(str(p) for p in Path(args.gen_dir).iterdir()    if p.suffix.lower() in EXTS)
    guided_paths = sorted(str(p) for p in Path(args.guided_dir).iterdir() if p.suffix.lower() in EXTS)

    # --- (1) subsample gen to match guided count ---
    n_guided = len(guided_paths)
    if len(gen_paths) > n_guided:
        rng = random.Random(42)
        gen_paths = rng.sample(gen_paths, n_guided)
        gen_paths.sort()
        print(f"Subsampled gen (no guide) from {len(gen_paths)} → {n_guided} to match guided count")

    print(f"Real images    : {len(real_paths):>5}  ({args.real_dir})")
    print(f"Gen (no guide) : {len(gen_paths):>5}  ({args.gen_dir})")
    print(f"Gen (guided)   : {len(guided_paths):>5}  ({args.guided_dir})")
    print(f"VGG layer      : {args.layer}\n")

    # ---- VGG extractor ----
    print("[1/3] Building VGG16 extractor...")
    model = build_vgg_extractor(args.layer)

    # ---- extract activations ----
    print("[2/3] Extracting VGG activations...")
    real_acts   = extract_channel_means(model, real_paths,   args.batch_size, "real")
    gen_acts    = extract_channel_means(model, gen_paths,    args.batch_size, "gen (no guide)")
    guided_acts = extract_channel_means(model, guided_paths, args.batch_size, "gen (guided)")

    print(f"  real   : {real_acts.shape}")
    print(f"  gen    : {gen_acts.shape}")
    print(f"  guided : {guided_acts.shape}")

    np.save(out_dir / "real_acts.npy",   real_acts)
    np.save(out_dir / "gen_acts.npy",    gen_acts)
    np.save(out_dir / "guided_acts.npy", guided_acts)

    # ---- statistics ----
    print("\n[3/3] Computing per-channel statistics...")
    stats = compute_all_stats(real_acts, gen_acts, guided_acts)

    csv_path = out_dir / "three_way_channel_stats.csv"
    fields = ["channel",
              "ks_real_gen", "ks_real_guided", "ks_gen_guided",
              "d_real_gen",  "d_real_guided",  "d_gen_guided",
              "gap_reduction",
              "mean_real", "mean_gen", "mean_guided",
              "std_real",  "std_gen",  "std_guided"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(stats)
    print(f"  Saved CSV → {csv_path}")

    improved = sum(1 for r in stats if r["gap_reduction"] > 0)
    worsened = sum(1 for r in stats if r["gap_reduction"] < 0)
    mean_red = np.mean([r["gap_reduction"] for r in stats])
    print(f"\n  Channels improved  : {improved}/{len(stats)}")
    print(f"  Channels worsened  : {worsened}/{len(stats)}")
    print(f"  Mean gap reduction : {mean_red:+.4f}")

    print(f"\n  Top-20 by KS(real, gen-no-guide):")
    print(f"  {'ch':>5}  {'KS(r,g)':>8}  {'KS(r,gd)':>9}  {'gap_red':>8}  "
          f"{'mean_r':>8}  {'mean_g':>8}  {'mean_gd':>9}")
    for r in stats[:20]:
        print(f"  {r['channel']:>5}  {r['ks_real_gen']:>8.4f}  "
              f"{r['ks_real_guided']:>9.4f}  {r['gap_reduction']:>+8.3f}  "
              f"{r['mean_real']:>8.4f}  {r['mean_gen']:>8.4f}  {r['mean_guided']:>9.4f}")

    n = args.n_top
    layer = args.layer

    # Figure 1 — most-distinct grid
    plot_distributions(stats, real_acts, gen_acts, guided_acts,
                       out_dir / f"distributions_{layer}.png", n_top=n)

    # Figure 2 — most-distinct vs most-similar (3-way)
    plot_distinct_vs_similar(stats, real_acts, gen_acts, guided_acts,
                             out_dir / f"distinct_vs_similar_{layer}.png",
                             n_pairs=n // 2)

    # Figure 3 — legacy 2-way channels re-plotted with 3 distributions
    legacy_csv = Path(args.legacy_stats_csv)
    if legacy_csv.exists():
        plot_legacy_channels(legacy_csv, real_acts, gen_acts, guided_acts,
                             stats,
                             out_dir / "legacy_distinct_vs_similar.png",
                             n_pairs=n // 2)
    else:
        print(f"  [skip] legacy CSV not found: {legacy_csv}")

    # Figures 4–7
    plot_gap_reduction(stats,     out_dir / f"gap_reduction_{layer}.png")
    plot_ks_comparison(stats,     out_dir / f"ks_comparison_{layer}.png", n_top=n)
    plot_improvement_scatter(stats, out_dir / f"improvement_scatter_{layer}.png")
    plot_mean_triple(stats, real_acts, gen_acts, guided_acts,
                     out_dir / f"mean_triple_{layer}.png", n_top=n)

    print(f"\nDone. All outputs → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_dir",   type=str,
                        default="/mnt/ultracube/datasets/imagenet/ILSVRC/Data/CLS-LOC/train/n02123394")
    parser.add_argument("--gen_dir",    type=str,
                        default="/mnt/ultracube/zec016/PixNerd/synthetic_cat_283")
    parser.add_argument("--guided_dir", type=str,
                        default="/mnt/ultracube/zec016/PixNerd/synthetic_cat_283_match_vggweight_50_01_09_topk_5")
    parser.add_argument("--layer",      type=str, default="relu3_3",
                        choices=list(VGG_LAYERS))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_top",      type=int, default=20)
    parser.add_argument("--legacy_stats_csv", type=str,
                        default="/mnt/ultracube/zec016/RAE/perceptual_gap_results/channel_stats.csv",
                        help="channel_stats.csv from the original 2-way analyze_perceptual_gap.py run")
    parser.add_argument("--out_dir",    type=str,
                        default="/mnt/ultracube/zec016/RAE/perceptual_gap_three_way_50_01_09_topk_5")
    args = parser.parse_args()
    main(args)
