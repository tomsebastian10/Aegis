"""Reproducible image-processing baseline for Sentinel-1 SAR flood segmentation.

Note: This module implements an explicit threshold-based SAR backscatter
baseline (Otsu thresholding + morphological cleanup), NOT a trained deep
learning model. It is designed to be fast, deterministic, and CPU-friendly
for the hackathon MVP while remaining compatible with future PyTorch models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.transform import Affine
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk, opening

MAX_RASTER_PIXELS = 64_000_000  # Guard against OOM on 6 GB laptops


@dataclass
class SegmentationResult:
    """Structured output from flood segmentation."""

    image_band: np.ndarray
    flood_mask: np.ndarray  # bool array (True = water/flood)
    valid_mask: np.ndarray  # bool array (True = valid pixel)
    threshold_value: float
    method_name: str
    crs: Optional[str]
    transform: Optional[Affine]
    bounds: Optional[tuple[float, float, float, float]]  # (left, bottom, right, top)
    band_count: int
    width: int
    height: int
    ground_truth_mask: Optional[np.ndarray] = None
    metrics: Optional[dict[str, float]] = None


def load_sar_raster(
    raster_path: Path | str,
    band_index: int = 1,
) -> tuple[np.ndarray, np.ndarray, Optional[str], Optional[Affine], Optional[tuple[float, float, float, float]], int]:
    """Load a raster band and valid-pixel mask using rasterio."""
    with rasterio.open(raster_path) as src:
        if src.width * src.height > MAX_RASTER_PIXELS:
            raise ValueError(
                f"Raster dimensions ({src.width}x{src.height}) exceed safety limit ({MAX_RASTER_PIXELS:,} pixels)."
            )
        band_idx = min(max(1, band_index), src.count)
        data = src.read(band_idx).astype(np.float32)
        nodata = src.nodata

        valid = np.isfinite(data)
        if nodata is not None and not np.isnan(nodata):
            valid &= data != nodata

        crs_str = src.crs.to_string() if src.crs else None
        bounds = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
        return data, valid, crs_str, src.transform, bounds, src.count


def compute_mask_metrics(pred_mask: np.ndarray, gt_raw: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    """Compute IoU, F1, Precision, Recall against a Sen1Floods11-style label (-1 = nodata, 0 = dry, 1 = water)."""
    eval_valid = valid_mask & (gt_raw >= 0)
    if not np.any(eval_valid):
        return {}

    y_pred = pred_mask[eval_valid].astype(bool)
    y_true = (gt_raw[eval_valid] == 1)

    tp = int(np.sum(y_pred & y_true))
    fp = int(np.sum(y_pred & ~y_true))
    fn = int(np.sum(~y_pred & y_true))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {
        "iou": round(iou, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "evaluated_pixels": int(np.sum(eval_valid)),
    }


def segment_flood_otsu(
    raster_path: Path | str,
    band_index: int = 1,
    apply_morphology: bool = True,
    morph_radius: int = 2,
    ground_truth_path: Optional[Path | str] = None,
) -> SegmentationResult:
    """Run deterministic Otsu backscatter thresholding to detect low-backscatter water.

    In Sentinel-1 SAR (dB), open water acts as a specular reflector and produces
    significantly lower backscatter (more negative dB) than land/urban surfaces.
    """
    data, valid, crs_str, transform, bounds, band_count = load_sar_raster(raster_path, band_index=band_index)

    valid_pixels = data[valid]
    if valid_pixels.size == 0:
        raise ValueError(f"No valid pixels found in raster: {raster_path}")

    # Clip extreme outliers for stable Otsu thresholding
    p1, p99 = np.percentile(valid_pixels, [1, 99])
    clipped = np.clip(valid_pixels, p1, p99)
    thresh = float(threshold_otsu(clipped))

    raw_mask = (data <= thresh) & valid

    if apply_morphology and morph_radius > 0:
        selem = disk(morph_radius)
        cleaned = opening(raw_mask, selem)
        cleaned = closing(cleaned, selem)
        flood_mask = cleaned & valid
        method_name = f"SAR Backscatter Otsu Baseline (band={band_index}, morph_r={morph_radius})"
    else:
        flood_mask = raw_mask
        method_name = f"SAR Backscatter Otsu Baseline (band={band_index}, raw)"

    gt_mask = None
    metrics = None
    if ground_truth_path is not None:
        with rasterio.open(ground_truth_path) as gt_src:
            gt_raw = gt_src.read(1)
        if gt_raw.shape == flood_mask.shape:
            gt_mask = gt_raw
            metrics = compute_mask_metrics(flood_mask, gt_raw, valid)

    return SegmentationResult(
        image_band=data,
        flood_mask=flood_mask,
        valid_mask=valid,
        threshold_value=round(thresh, 4),
        method_name=method_name,
        crs=crs_str,
        transform=transform,
        bounds=bounds,
        band_count=band_count,
        width=data.shape[1],
        height=data.shape[0],
        ground_truth_mask=gt_mask,
        metrics=metrics,
    )


def save_side_by_side_visualization(
    result: SegmentationResult,
    output_path: Path | str,
    title: str = "Aegis Flood Assessment — SAR & Mask",
) -> Path:
    """Save side-by-side visualization of SAR input, detected flood mask, and optional ground truth."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    has_gt = result.ground_truth_mask is not None
    ncols = 3 if has_gt else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 5), dpi=150)

    valid_vals = result.image_band[result.valid_mask]
    vmin, vmax = np.percentile(valid_vals, [2, 98]) if valid_vals.size > 0 else (None, None)

    axes[0].imshow(result.image_band, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Input Raster (SAR Backscatter)")
    axes[0].axis("off")

    axes[1].imshow(result.image_band, cmap="gray", vmin=vmin, vmax=vmax)
    overlay = np.ma.masked_where(~result.flood_mask, result.flood_mask)
    axes[1].imshow(overlay, cmap="cool", alpha=0.55)
    axes[1].set_title(f"Baseline Flood Mask\n(Otsu thresh={result.threshold_value:.2f})")
    axes[1].axis("off")

    if has_gt and result.ground_truth_mask is not None:
        gt_display = np.where(result.ground_truth_mask == 1, 1.0, np.nan)
        axes[2].imshow(result.image_band, cmap="gray", vmin=vmin, vmax=vmax)
        axes[2].imshow(gt_display, cmap="Blues", alpha=0.6, vmin=0, vmax=1)
        iou_txt = f"IoU={result.metrics['iou']:.3f}" if result.metrics else "N/A"
        axes[2].set_title(f"Reference Label ({iou_txt})")
        axes[2].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path

