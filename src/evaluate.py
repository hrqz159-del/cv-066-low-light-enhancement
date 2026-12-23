"""Evaluate low-light enhancement methods on LOL eval15 (COM404 CV-066).

Computes per-image and aggregate PSNR and SSIM against normal-light references,
saves ``results/metrics_summary.csv``, and generates:
  - ``results/visual_comparison.png`` (5-column comparison grid + failure cases)
  - ``results/histograms_comparison.png`` (before/after V-channel histograms & CDF)
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Ensure sibling imports work when invoked as `python src/evaluate.py`.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from enhance import CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, GAMMA, enhance_all  # noqa: E402
from prepare_data import ImagePair, load_eval15_pairs  # noqa: E402

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT_DIR = SRC_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
METRICS_CSV = RESULTS_DIR / "metrics_summary.csv"
VISUAL_GRID_PNG = RESULTS_DIR / "visual_comparison.png"
HISTOGRAMS_PNG = RESULTS_DIR / "histograms_comparison.png"

METHODS = ["low", "gamma", "global_he", "clahe"]
METHOD_LABELS = {
    "low": "Low-Light Input",
    "gamma": f"Gamma Baseline\n(γ={GAMMA}, BGR)",
    "global_he": "Global HE\n(HSV V-channel)",
    "clahe": f"CLAHE\n(clip={CLAHE_CLIP_LIMIT}, {CLAHE_TILE_GRID_SIZE[0]}×{CLAHE_TILE_GRID_SIZE[1]}, V)",
    "high": "Normal-Light\nReference (GT)",
}
METHOD_COLORS = {
    "low": "#2c3e50",
    "gamma": "#e67e22",
    "global_he": "#c0392b",
    "clahe": "#16a085",
    "high": "#2980b9",
}


def _to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _v_channel(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]


def _compute_metrics(est_bgr: np.ndarray, ref_bgr: np.ndarray) -> Tuple[float, float, float]:
    """Return (PSNR dB, SSIM, mean V-channel intensity)."""
    est_rgb = _to_rgb(est_bgr)
    ref_rgb = _to_rgb(ref_bgr)
    psnr_val = float(peak_signal_noise_ratio(ref_rgb, est_rgb, data_range=255))
    ssim_val = float(structural_similarity(ref_rgb, est_rgb, channel_axis=2, data_range=255))
    mean_v = float(_v_channel(est_bgr).mean())
    return psnr_val, ssim_val, mean_v


def _v_histogram_pdf(bgr: np.ndarray) -> np.ndarray:
    v = _v_channel(bgr)
    hist = cv2.calcHist([v], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = hist.sum()
    return hist / total if total > 0 else hist


def _select_showcase_rows(rows: List[dict]) -> List[Tuple[int, str, bool]]:
    """Deterministically pick 5 rows: best, 2nd/best-HE, median, and 2 failure cases."""
    used: set[int] = set()
    picked: List[Tuple[int, str, bool]] = []

    best_clahe = max(range(len(rows)), key=lambda i: rows[i]["clahe_psnr_db"])
    picked.append((best_clahe, "Best CLAHE PSNR", False))
    used.add(best_clahe)

    best_he = max(
        (i for i in range(len(rows)) if i not in used),
        key=lambda i: rows[i]["global_he_psnr_db"],
    )
    picked.append((best_he, "Best Global HE PSNR", False))
    used.add(best_he)

    sorted_clahe = sorted(range(len(rows)), key=lambda i: rows[i]["clahe_psnr_db"])
    median_candidates = [i for i in sorted_clahe if i not in used]
    median_idx = median_candidates[len(median_candidates) // 2]
    picked.append((median_idx, "Median Scene", False))
    used.add(median_idx)

    # Failure #1: lowest CLAHE PSNR (typically ultra-dark input / weak lift or noise).
    fail1 = min(
        (i for i in range(len(rows)) if i not in used),
        key=lambda i: rows[i]["clahe_psnr_db"],
    )
    picked.append((fail1, "Failure Case #1 (Lowest CLAHE PSNR)", True))
    used.add(fail1)

    # Failure #2: lowest CLAHE SSIM among remaining (noise/structure degradation).
    fail2 = min(
        (i for i in range(len(rows)) if i not in used),
        key=lambda i: rows[i]["clahe_ssim"],
    )
    picked.append((fail2, "Failure Case #2 (Lowest CLAHE SSIM)", True))
    used.add(fail2)

    return picked


def _save_csv(rows: List[dict], stats: Dict[str, dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image",
        "low_v_mean",
        "high_v_mean",
        "low_psnr_db",
        "low_ssim",
        "gamma_psnr_db",
        "gamma_ssim",
        "gamma_v_mean",
        "global_he_psnr_db",
        "global_he_ssim",
        "global_he_v_mean",
        "clahe_psnr_db",
        "clahe_ssim",
        "clahe_v_mean",
    ]
    with METRICS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in fieldnames})
        for stat_label in ("MEAN", "STD", "MIN", "MAX"):
            s = stats[stat_label]
            writer.writerow({k: (f"{s[k]:.4f}" if isinstance(s[k], float) else s[k]) for k in fieldnames})


def _plot_visual_grid(
    pairs: List[ImagePair],
    all_outputs: List[Dict[str, np.ndarray]],
    rows: List[dict],
    showcase: List[Tuple[int, str, bool]],
) -> None:
    n_rows = len(showcase)
    col_keys = ["low", "gamma", "global_he", "clahe", "high"]
    fig, axes = plt.subplots(
        n_rows,
        len(col_keys),
        figsize=(16.5, 2.75 * n_rows + 1.0),
        dpi=220,
    )
    fig.patch.set_facecolor("#ffffff")

    for r_pos, (idx, tag, is_failure) in enumerate(showcase):
        pair = pairs[idx]
        outs = all_outputs[idx]
        metrics_row = rows[idx]

        for c_pos, key in enumerate(col_keys):
            ax = axes[r_pos, c_pos]
            bgr = pair.low_bgr if key == "low" else pair.high_bgr if key == "high" else outs[key]
            ax.imshow(_to_rgb(bgr))
            ax.set_xticks([])
            ax.set_yticks([])

            edge_color = "#c0392b" if is_failure else "#bdc3c7"
            line_w = 2.6 if is_failure else 0.9
            for spine in ax.spines.values():
                spine.set_edgecolor(edge_color)
                spine.set_linewidth(line_w)

            if r_pos == 0:
                ax.set_title(
                    METHOD_LABELS[key],
                    fontsize=10.5,
                    fontweight="bold",
                    color="#1f2d3d",
                    pad=8,
                )

            if key == "high":
                badge = f"Ref  |  μV={metrics_row['high_v_mean']:.1f}"
            else:
                p_val = metrics_row[f"{key}_psnr_db"]
                s_val = metrics_row[f"{key}_ssim"]
                v_val = metrics_row[f"{key}_v_mean"] if key != "low" else metrics_row["low_v_mean"]
                badge = f"{p_val:.2f} dB | SSIM {s_val:.3f} | μV={v_val:.1f}"

            ax.text(
                0.5,
                0.03,
                badge,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#ffffff",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="#8e1b13" if is_failure else "#1b2631",
                    alpha=0.80,
                    edgecolor="none",
                ),
            )

            if c_pos == 0:
                row_label = f"{pair.name}\n{tag}"
                ax.set_ylabel(
                    row_label,
                    fontsize=8.6,
                    fontweight="bold",
                    color="#a93226" if is_failure else "#1f2d3d",
                    labelpad=8,
                )

    fig.suptitle(
        "LOL eval15 Visual Comparison — Gamma (γ=0.4) vs. Global HE (V) vs. CLAHE (V)\n"
        "Red-bordered rows highlight real failure cases (noise amplification / under-enhancement in ultra-dark regions)",
        fontsize=12.5,
        fontweight="bold",
        color="#1a252f",
        y=0.985,
    )
    plt.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.02, wspace=0.04, hspace=0.10)
    fig.savefig(VISUAL_GRID_PNG, dpi=220, facecolor="#ffffff")
    plt.close(fig)


def _plot_histograms(
    pairs: List[ImagePair],
    all_outputs: List[Dict[str, np.ndarray]],
    rows: List[dict],
    best_idx: int,
    worst_idx: int,
) -> None:
    bins = np.arange(256)
    series_keys = ["low", "gamma", "global_he", "clahe", "high"]
    short_labels = {
        "low": "Low-Light Input",
        "gamma": f"Gamma (γ={GAMMA})",
        "global_he": "Global HE (V)",
        "clahe": "CLAHE (2.0, 8×8, V)",
        "high": "Normal-Light Ref",
    }

    mean_hists: Dict[str, np.ndarray] = {}
    for key in series_keys:
        h_list = []
        for pair, outs in zip(pairs, all_outputs):
            bgr = pair.low_bgr if key == "low" else pair.high_bgr if key == "high" else outs[key]
            h_list.append(_v_histogram_pdf(bgr))
        mean_hists[key] = np.mean(h_list, axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # (1) Dataset-average V-channel PDF
    ax = axes[0, 0]
    for key in series_keys:
        ls = "--" if key == "high" else "-"
        lw = 2.0 if key in {"clahe", "high", "low"} else 1.5
        ax.plot(bins, mean_hists[key], label=short_labels[key], color=METHOD_COLORS[key], linestyle=ls, linewidth=lw)
    ax.set_title("(a) Mean V-Channel Histogram (All 15 Pairs)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("V-Channel Intensity (0–255)")
    ax.set_ylabel("Normalized Pixel Probability")
    ax.set_xlim(0, 255)
    ax.set_ylim(0, min(0.06, float(mean_hists["low"].max()) * 1.15))
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")

    # (2) Dataset-average V-channel CDF
    ax = axes[0, 1]
    for key in series_keys:
        cdf = np.cumsum(mean_hists[key])
        ls = "--" if key == "high" else "-"
        lw = 2.0 if key in {"clahe", "high", "low"} else 1.5
        ax.plot(bins, cdf, label=short_labels[key], color=METHOD_COLORS[key], linestyle=ls, linewidth=lw)
    ax.set_title("(b) Mean V-Channel CDF (All 15 Pairs)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("V-Channel Intensity (0–255)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_xlim(0, 255)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.legend(fontsize=8.2, frameon=True, loc="lower right")

    # (3) Best CLAHE pair
    for ax, idx, title_prefix in [
        (axes[1, 0], best_idx, "(c) Best CLAHE Scene"),
        (axes[1, 1], worst_idx, "(d) Failure Case #1"),
    ]:
        pair = pairs[idx]
        outs = all_outputs[idx]
        r = rows[idx]
        for key in series_keys:
            bgr = pair.low_bgr if key == "low" else pair.high_bgr if key == "high" else outs[key]
            pdf = _v_histogram_pdf(bgr)
            ls = "--" if key == "high" else "-"
            lw = 1.9 if key in {"clahe", "high", "low"} else 1.4
            ax.plot(bins, pdf, label=short_labels[key], color=METHOD_COLORS[key], linestyle=ls, linewidth=lw)
        ax.set_title(
            f"{title_prefix}: {pair.name} (Low μV={r['low_v_mean']:.1f}, CLAHE={r['clahe_psnr_db']:.2f} dB)",
            fontsize=10.3,
            fontweight="bold",
        )
        ax.set_xlabel("V-Channel Intensity (0–255)")
        ax.set_ylabel("Normalized Pixel Probability")
        ax.set_xlim(0, 255)
        low_peak = float(_v_histogram_pdf(pair.low_bgr).max())
        ax.set_ylim(0, min(0.10, max(0.03, low_peak * 0.85)))
        ax.grid(True, alpha=0.28, linestyle=":")
        ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    fig.suptitle(
        "Before/After HSV V-Channel Intensity Histograms on LOL eval15",
        fontsize=13.0,
        fontweight="bold",
        color="#1a252f",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(HISTOGRAMS_PNG, dpi=220, facecolor="#ffffff")
    plt.close(fig)


def evaluate() -> Tuple[List[dict], Dict[str, dict], List[Tuple[int, str, bool]]]:
    pairs = load_eval15_pairs()
    rows: List[dict] = []
    all_outputs: List[Dict[str, np.ndarray]] = []

    for pair in pairs:
        outs = enhance_all(pair.low_bgr)
        all_outputs.append(outs)

        low_psnr, low_ssim, low_v = _compute_metrics(pair.low_bgr, pair.high_bgr)
        high_v = float(_v_channel(pair.high_bgr).mean())
        row = {
            "image": pair.name,
            "low_v_mean": low_v,
            "high_v_mean": high_v,
            "low_psnr_db": low_psnr,
            "low_ssim": low_ssim,
        }
        for key in ("gamma", "global_he", "clahe"):
            p_val, s_val, v_val = _compute_metrics(outs[key], pair.high_bgr)
            row[f"{key}_psnr_db"] = p_val
            row[f"{key}_ssim"] = s_val
            row[f"{key}_v_mean"] = v_val
        rows.append(row)

    numeric_keys = [k for k in rows[0].keys() if k != "image"]
    stats: Dict[str, dict] = {}
    for label, fn in (("MEAN", np.mean), ("STD", np.std), ("MIN", np.min), ("MAX", np.max)):
        stats[label] = {"image": label, **{k: float(fn([r[k] for r in rows])) for k in numeric_keys}}

    showcase = _select_showcase_rows(rows)
    _save_csv(rows, stats)
    _plot_visual_grid(pairs, all_outputs, rows, showcase)
    _plot_histograms(pairs, all_outputs, rows, best_idx=showcase[0][0], worst_idx=showcase[3][0])

    # Print formatted results table to stdout.
    print("\n=== LOL eval15 Quantitative Evaluation (n = 15 pairs, seed = 42) ===")
    header = (
        f"{'Image':>8} | {'Low μV':>6} | {'Low PSNR/SSIM':>14} | "
        f"{'Gamma PSNR/SSIM':>15} | {'GlobHE PSNR/SSIM':>16} | {'CLAHE PSNR/SSIM':>15}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['image']:>8} | {r['low_v_mean']:6.2f} | "
            f"{r['low_psnr_db']:6.2f} / {r['low_ssim']:5.3f} | "
            f"{r['gamma_psnr_db']:6.2f} / {r['gamma_ssim']:5.3f}  | "
            f"{r['global_he_psnr_db']:6.2f} / {r['global_he_ssim']:5.3f}   | "
            f"{r['clahe_psnr_db']:6.2f} / {r['clahe_ssim']:5.3f}"
        )
    print("-" * len(header))
    for label in ("MEAN", "STD"):
        s = stats[label]
        print(
            f"{label:>8} | {s['low_v_mean']:6.2f} | "
            f"{s['low_psnr_db']:6.2f} / {s['low_ssim']:5.3f} | "
            f"{s['gamma_psnr_db']:6.2f} / {s['gamma_ssim']:5.3f}  | "
            f"{s['global_he_psnr_db']:6.2f} / {s['global_he_ssim']:5.3f}   | "
            f"{s['clahe_psnr_db']:6.2f} / {s['clahe_ssim']:5.3f}"
        )

    print("\nSelected showcase rows for visual_comparison.png:")
    for idx, tag, is_fail in showcase:
        print(f"  - {rows[idx]['image']:>7} : {tag}{' [FAILURE]' if is_fail else ''}")

    print(f"\nSaved:\n  - {METRICS_CSV}\n  - {VISUAL_GRID_PNG}\n  - {HISTOGRAMS_PNG}")
    return rows, stats, showcase


if __name__ == "__main__":
    evaluate()
