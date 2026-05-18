"""
visualize_perceptual_gap.py

FRAME-style visualisation of per-channel filter-response histograms.

For each of the top-N discriminative VGG channels we:
  1. Quantise the activation range into B bins (32 or 64).
  2. Compute the normalised histogram (empirical marginal) for
     generated images and for retrieved real images.
  3. Plot the histograms and the log-ratio  λ(ξ) = log p_gen(ξ)/p_real(ξ),
     which is exactly the FRAME discriminability potential for that filter.

Additional outputs
  - Ranked KS bar chart (all channels)
  - Per-channel potential heatmap  (top-K channels × B bins)
  - Scatter: Cohen's d vs KS statistic

Usage
-----
  python visualize_perceptual_gap.py \
      --results_dir ./perceptual_gap_results \
      --n_bins 64 \
      --n_top 20 \
      --out_dir ./perceptual_gap_viz
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from tqdm import tqdm


############################################################
# HELPERS
############################################################

def load_stats(csv_path):
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "channel"   : int(r["channel"]),
                "ks_stat"   : float(r["ks_stat"]),
                "ks_p"      : float(r["ks_p"]),
                "cohens_d"  : float(r["cohens_d"]),
                "mean_gen"  : float(r["mean_gen"]),
                "mean_real" : float(r["mean_real"]),
                "std_gen"   : float(r["std_gen"]),
                "std_real"  : float(r["std_real"]),
            })
    rows.sort(key=lambda x: x["ks_stat"], reverse=True)
    return rows


def compute_frame_potential(gen_vals, real_vals, n_bins, eps=1e-6):
    """
    Quantise both distributions into `n_bins` equal-width bins
    over their joint range and return:
        bin_centres, p_gen, p_real, log_ratio
    This is the FRAME-style piecewise-constant potential function λ(ξ).
    """
    lo  = min(gen_vals.min(), real_vals.min())
    hi  = max(gen_vals.max(), real_vals.max())
    edges = np.linspace(lo, hi, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    p_gen,  _ = np.histogram(gen_vals,  bins=edges, density=True)
    p_real, _ = np.histogram(real_vals, bins=edges, density=True)

    # smooth with eps so log doesn't explode
    p_gen  = p_gen  + eps
    p_real = p_real + eps
    p_gen  = p_gen  / p_gen.sum()
    p_real = p_real / p_real.sum()

    log_ratio = np.log(p_gen / p_real)          # λ(ξ) in FRAME notation
    return centres, p_gen, p_real, log_ratio


############################################################
# FIGURE 1 — per-channel FRAME potential panels
############################################################

def plot_frame_panels(top_stats, gen_acts, real_acts, n_bins, out_path, n_top=20):
    """
    For each top channel: two sub-panels side by side
      Left:  normalised histograms (generated / real)
      Right: log-ratio potential  λ(ξ) = log p_gen / p_real
    Laid out in a grid of  ceil(n_top/2)  rows × 4 columns.
    """
    n_show  = min(n_top, len(top_stats))
    n_cols  = 4           # pairs of (hist, potential) columns
    n_pairs = 2           # 2 channels per row
    n_rows  = (n_show + n_pairs - 1) // n_pairs

    fig_w = n_cols * 3.5
    fig_h = n_rows * 3.2
    fig   = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(n_rows, n_pairs, figure=fig,
                              hspace=0.55, wspace=0.35)

    for i, row in enumerate(top_stats[:n_show]):
        c   = row["channel"]
        g   = gen_acts[:, c]
        r   = real_acts[:, c]
        ctrs, p_gen, p_real, logr = compute_frame_potential(g, r, n_bins)
        bw  = ctrs[1] - ctrs[0]

        r_idx = i // n_pairs
        c_idx = i  % n_pairs
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[r_idx, c_idx],
            wspace=0.4
        )
        ax_hist = fig.add_subplot(inner[0])
        ax_pot  = fig.add_subplot(inner[1])

        # --- histogram ---
        ax_hist.bar(ctrs, p_gen,  width=bw * 0.45, align="center",
                    alpha=0.75, color="#e05c2e", label="gen")
        ax_hist.bar(ctrs, p_real, width=bw * 0.45, align="edge",
                    alpha=0.75, color="#2e7be0", label="real")
        ax_hist.set_title(f"ch {c}  KS={row['ks_stat']:.3f}  d={row['cohens_d']:+.2f}",
                          fontsize=7.5)
        ax_hist.set_xlabel("activation", fontsize=6.5)
        ax_hist.set_ylabel("p(bin)", fontsize=6.5)
        ax_hist.tick_params(labelsize=5.5)
        if i == 0:
            ax_hist.legend(fontsize=5.5)

        # --- FRAME potential λ(ξ) ---
        colours = np.where(logr >= 0, "#e05c2e", "#2e7be0")
        ax_pot.bar(ctrs, logr, width=bw * 0.9, color=colours, alpha=0.85)
        ax_pot.axhline(0, color="k", linewidth=0.6)
        ax_pot.set_title(f"λ(ξ) = log p_gen/p_real", fontsize=7.5)
        ax_pot.set_xlabel("activation", fontsize=6.5)
        ax_pot.set_ylabel("log-ratio", fontsize=6.5)
        ax_pot.tick_params(labelsize=5.5)

    fig.suptitle(
        f"FRAME-style discriminability potentials  (top-{n_show} VGG channels, {n_bins} bins)\n"
        "Orange bars = regions over-represented in generated images; "
        "blue bars = under-represented",
        fontsize=9, y=1.01
    )
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Saved FRAME potential panels → {out_path}")


############################################################
# FIGURE 2 — potential heatmap (channels × bins)
############################################################

def plot_potential_heatmap(top_stats, gen_acts, real_acts, n_bins, out_path, n_top=40):
    """
    Heatmap of log-ratio potentials: rows = top channels, cols = bins.
    Signed colour (red = over-generated, blue = under-generated).
    """
    n_show = min(n_top, len(top_stats))
    logr_matrix = np.zeros((n_show, n_bins))

    for i, row in enumerate(top_stats[:n_show]):
        c = row["channel"]
        ctrs, p_gen, p_real, logr = compute_frame_potential(
            gen_acts[:, c], real_acts[:, c], n_bins
        )
        logr_matrix[i] = logr

    vmax = np.abs(logr_matrix).max() * 0.9
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(max(10, n_bins // 3), n_show * 0.35 + 2))
    im = ax.imshow(logr_matrix, aspect="auto", cmap="RdBu_r",
                   norm=norm, interpolation="nearest")

    ax.set_yticks(range(n_show))
    ax.set_yticklabels(
        [f"ch {r['channel']} (KS={r['ks_stat']:.3f}, d={r['cohens_d']:+.2f})"
         for r in top_stats[:n_show]],
        fontsize=6
    )
    ax.set_xlabel(f"Quantisation bin (0 → {n_bins-1})", fontsize=8)
    ax.set_title(
        f"λ(ξ) = log p_gen / p_real  —  top-{n_show} discriminative channels\n"
        "Red: over-represented in generated  |  Blue: under-represented",
        fontsize=9
    )
    plt.colorbar(im, ax=ax, label="log-ratio", fraction=0.015, pad=0.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Saved potential heatmap → {out_path}")


############################################################
# FIGURE 3 — ranked KS bar chart with Cohen's d colouring
############################################################

def plot_ks_ranked(stats, out_path):
    ks   = [r["ks_stat"]  for r in stats]
    d    = [r["cohens_d"] for r in stats]
    cmap = plt.cm.coolwarm
    norm = plt.Normalize(vmin=-max(abs(v) for v in d), vmax=max(abs(v) for v in d))
    colours = [cmap(norm(v)) for v in d]

    fig, ax = plt.subplots(figsize=(max(12, len(ks) // 5), 4))
    ax.bar(range(len(ks)), ks, width=1.0, color=colours)
    ax.set_xlabel("Channel rank (most → least discriminative)", fontsize=9)
    ax.set_ylabel("KS statistic", fontsize=9)
    ax.set_title("Per-channel KS statistic (colour = Cohen's d: red=gen>real, blue=gen<real)", fontsize=9)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Cohen's d", fraction=0.02, pad=0.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved ranked KS bar → {out_path}")


############################################################
# FIGURE 4 — Cohen's d vs KS scatter
############################################################

def plot_scatter(stats, out_path):
    ks = np.array([r["ks_stat"]  for r in stats])
    d  = np.array([r["cohens_d"] for r in stats])
    ch = [r["channel"] for r in stats]

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(d, ks, c=ks, cmap="viridis", s=18, alpha=0.75)
    plt.colorbar(sc, ax=ax, label="KS statistic")

    # annotate top-10
    top_idx = np.argsort(ks)[::-1][:10]
    for i in top_idx:
        ax.annotate(str(ch[i]), (d[i], ks[i]),
                    fontsize=6, xytext=(4, 2), textcoords="offset points")

    ax.axvline(0, color="k", linewidth=0.6, linestyle="--")
    ax.set_xlabel("Cohen's d  (positive = gen > real)", fontsize=9)
    ax.set_ylabel("KS statistic", fontsize=9)
    ax.set_title("Discriminability of each VGG channel\n(top-10 annotated)", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved Cohen's d vs KS scatter → {out_path}")


############################################################
# FIGURE 5 — per-channel mean activation bar chart
############################################################

def plot_mean_comparison(stats, out_path, n_top=40):
    n_show   = min(n_top, len(stats))
    top      = stats[:n_show]
    channels = [r["channel"] for r in top]
    m_gen    = np.array([r["mean_gen"]  for r in top])
    m_real   = np.array([r["mean_real"] for r in top])
    std_gen  = np.array([r["std_gen"]   for r in top])
    std_real = np.array([r["std_real"]  for r in top])
    xs = np.arange(n_show)
    bw = 0.38

    fig, ax = plt.subplots(figsize=(max(12, n_show // 2), 4))
    ax.bar(xs - bw/2, m_gen,  bw, yerr=std_gen,  capsize=3,
           color="#e05c2e", alpha=0.8, label="generated")
    ax.bar(xs + bw/2, m_real, bw, yerr=std_real, capsize=3,
           color="#2e7be0", alpha=0.8, label="real")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"ch{c}" for c in channels], rotation=70, fontsize=6)
    ax.set_ylabel("spatial-mean activation (±1σ)", fontsize=9)
    ax.set_title(f"Top-{n_show} channels: mean activation comparison (generated vs real)", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved mean comparison bar chart → {out_path}")


############################################################
# MAIN
############################################################

def main(args):
    results_dir = Path(args.results_dir)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading activations and stats...")
    gen_acts  = np.load(results_dir / "gen_acts.npy")    # (N_gen,  C)
    real_acts = np.load(results_dir / "real_acts.npy")   # (N_real, C)
    stats     = load_stats(results_dir / "channel_stats.csv")

    print(f"  Generated:  {gen_acts.shape}  ({gen_acts.shape[0]} images, {gen_acts.shape[1]} channels)")
    print(f"  Real:       {real_acts.shape}")
    print(f"  Stats rows: {len(stats)}")
    print(f"  Bins:       {args.n_bins}")

    # Figure 1 — FRAME potential panels
    print("\n[1/5] FRAME potential panels...")
    plot_frame_panels(
        stats, gen_acts, real_acts,
        n_bins   = args.n_bins,
        out_path = out_dir / f"frame_potentials_{args.n_bins}bins.png",
        n_top    = args.n_top,
    )

    # Figure 2 — potential heatmap
    print("[2/5] Potential heatmap...")
    plot_potential_heatmap(
        stats, gen_acts, real_acts,
        n_bins   = args.n_bins,
        out_path = out_dir / f"potential_heatmap_{args.n_bins}bins.png",
        n_top    = min(args.n_top * 2, len(stats)),
    )

    # Figure 3 — ranked KS bar
    print("[3/5] Ranked KS bar chart...")
    plot_ks_ranked(stats, out_dir / "ks_ranked.png")

    # Figure 4 — scatter
    print("[4/5] Cohen's d vs KS scatter...")
    plot_scatter(stats, out_dir / "cohens_d_vs_ks.png")

    # Figure 5 — mean comparison
    print("[5/5] Mean activation comparison...")
    plot_mean_comparison(stats, out_dir / "mean_comparison.png", n_top=args.n_top * 2)

    # --- text summary ---
    sep = "-" * 72
    print(f"\n{sep}")
    print("FRAME-STYLE INTERPRETATION SUMMARY")
    print(sep)
    print(f"VGG layer analysed : {gen_acts.shape[1]} channels")
    print(f"Generated images   : {gen_acts.shape[0]}")
    print(f"Retrieved real imgs: {real_acts.shape[0]}")
    print(f"Quantisation bins  : {args.n_bins}")
    print()
    print("Top-20 discriminative channels and their FRAME potential character:")
    print(f"  {'ch':>5}  {'KS':>6}  {'Cohen d':>8}  {'character':<45}")
    for r in stats[:20]:
        c = r["cohens_d"]
        if abs(c) < 0.3:
            char = "weakly discriminative"
        elif c > 0:
            char = f"OVER-activated in generated  (+{c:.2f}σ)"
        else:
            char = f"UNDER-activated in generated ({c:.2f}σ)"
        print(f"  {r['channel']:>5}  {r['ks_stat']:>6.4f}  {r['cohens_d']:>+8.3f}  {char}")

    n_over  = sum(1 for r in stats if r["cohens_d"] > 0.3)
    n_under = sum(1 for r in stats if r["cohens_d"] < -0.3)
    print()
    print(f"Channels over-activated  in generated (d>0.3): {n_over}/{len(stats)}")
    print(f"Channels under-activated in generated (d<-0.3): {n_under}/{len(stats)}")
    print(f"\nAll figures saved to: {out_dir}")
    print(sep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str,
                        default="/mnt/ultracube/zec016/RAE/perceptual_gap_results")
    parser.add_argument("--out_dir",     type=str,
                        default="/mnt/ultracube/zec016/RAE/perceptual_gap_viz")
    parser.add_argument("--n_bins",      type=int, default=64,
                        help="Number of quantisation bins (32 or 64 recommended)")
    parser.add_argument("--n_top",       type=int, default=20,
                        help="Number of top channels to include in detailed plots")
    args = parser.parse_args()
    main(args)
