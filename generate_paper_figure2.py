"""
Generate publication-quality Figure 2 for IEEE / MICCAI paper:
"Multi-Panel Diagnostic Delineations and Pixel-Level Error Analysis"
(a) Raw Axial CT
(b) Ground Truth Mask
(c) AsymPT Prediction
(d) Decomposed Error Map (Green=TP, Red=FN, Yellow=FP, Magenta=Confusion)

Outputs:
1. Full 4-panel publication figure: figure2_qualitative.pdf & figure2_qualitative.png (300 DPI)
2. Individual cropped high-res sub-panels:
   - fig2_a_raw_ct.png
   - fig2_b_ground_truth.png
   - fig2_c_prediction.png
   - fig2_d_error_map.png
   - fig2_organ_legend.png
"""

import os
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib as mpl

# Set publication style typography
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 10
mpl.rcParams['axes.titlesize'] = 11
mpl.rcParams['figure.dpi'] = 300

from utils.visualization import SYNAPSE_COLORS, get_colormap
from datasets.synapse import SynapseDataset


def export_figure2(
    model,
    val_dataset,
    device,
    output_dir="./outputs",
    slice_idx=None,
    num_classes=9,
    dpi=300
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    CLASS_NAMES = [
        SynapseDataset.CLASSES[i].replace('_', ' ').title()
        for i in range(num_classes)
    ]
    
    # 1. Select the most informative, high-diversity slice if not explicitly provided
    if slice_idx is None:
        scored = []
        for i in range(len(val_dataset.labels)):
            lbl = val_dataset.labels[i]
            organs = set(lbl.unique().tolist()) - {0}
            fg_pixels = (lbl > 0).sum().item()
            if len(organs) >= 3:
                scored.append((len(organs) * 10000 + fg_pixels, i))
        scored.sort(key=lambda x: -x[0])
        slice_idx = scored[0][1] if scored else 0

    print(f"Generating Figure 2 for representative slice index {slice_idx}...")

    img_tensor = val_dataset.images[slice_idx].unsqueeze(0).to(device)
    gt_mask = val_dataset.labels[slice_idx].cpu().numpy()
    ct_slice = val_dataset.images[slice_idx][0].cpu().numpy()

    # Model inference
    model.eval()
    with torch.no_grad():
        out = model(img_tensor)
        pred_mask = torch.argmax(out['seg'], dim=1)[0].cpu().numpy()

    # Foreground Dice
    fg_gt = gt_mask > 0
    fg_pred = pred_mask > 0
    slice_dice = (2.0 * np.logical_and(fg_gt, fg_pred).sum()) / (fg_gt.sum() + fg_pred.sum() + 1e-6)

    # 4-Color Error Map (Matching Paper Text)
    # Green = TP, Red = FN, Yellow = FP, Magenta = Inter-organ Confusion
    error_overlay = np.zeros((*gt_mask.shape, 4), dtype=np.float32)
    correct_fg = (pred_mask == gt_mask) & (gt_mask > 0)
    false_pos = (pred_mask > 0) & (gt_mask == 0)
    false_neg = (pred_mask == 0) & (gt_mask > 0)
    confusion = (pred_mask > 0) & (gt_mask > 0) & (pred_mask != gt_mask)

    error_overlay[correct_fg] = [0.0, 0.85, 0.0, 0.65]   # Green: True Positive
    error_overlay[false_neg]  = [0.90, 0.0, 0.0, 0.75]   # Red: False Negative
    error_overlay[false_pos]  = [0.95, 0.90, 0.0, 0.65]  # Yellow: False Positive
    error_overlay[confusion]  = [0.85, 0.0, 0.85, 0.75]  # Magenta: Inter-organ Confusion

    cmap = get_colormap(num_classes)

    # ──────────────────────────────────────────────────────────────────────────
    # Save Individual Panels (Ideal for LaTeX subfloats or \fbox replacement)
    # ──────────────────────────────────────────────────────────────────────────
    fig_a, ax = plt.subplots(figsize=(4, 4), dpi=dpi)
    ax.imshow(ct_slice, cmap='gray')
    ax.axis('off')
    plt.tight_layout(pad=0)
    fig_a.savefig(output_path / "fig2_a_raw_ct.png", bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close(fig_a)

    fig_b, ax = plt.subplots(figsize=(4, 4), dpi=dpi)
    ax.imshow(gt_mask, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation='nearest')
    ax.axis('off')
    plt.tight_layout(pad=0)
    fig_b.savefig(output_path / "fig2_b_ground_truth.png", bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close(fig_b)

    fig_c, ax = plt.subplots(figsize=(4, 4), dpi=dpi)
    ax.imshow(pred_mask, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation='nearest')
    ax.axis('off')
    plt.tight_layout(pad=0)
    fig_c.savefig(output_path / "fig2_c_prediction.png", bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close(fig_c)

    fig_d, ax = plt.subplots(figsize=(4, 4), dpi=dpi)
    ax.imshow(ct_slice, cmap='gray', alpha=0.45)
    ax.imshow(error_overlay)
    ax.axis('off')
    plt.tight_layout(pad=0)
    fig_d.savefig(output_path / "fig2_d_error_map.png", bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close(fig_d)

    # ──────────────────────────────────────────────────────────────────────────
    # Save Full Composite Figure (Matching IEEE Two-Column Layout)
    # ──────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), dpi=dpi)

    # (a) Raw Axial CT
    axes[0].imshow(ct_slice, cmap='gray')
    axes[0].set_title('(a) Raw Axial CT', fontsize=12, pad=8, weight='semibold')
    axes[0].axis('off')

    # (b) Ground Truth Mask
    axes[1].imshow(gt_mask, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation='nearest')
    axes[1].set_title('(b) Ground Truth Mask', fontsize=12, pad=8, weight='semibold')
    axes[1].axis('off')

    # (c) AsymPT Prediction
    axes[2].imshow(pred_mask, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation='nearest')
    axes[2].set_title(f'(c) AsymPT Prediction (DSC: {slice_dice * 100:.1f}%)', fontsize=12, pad=8, weight='semibold')
    axes[2].axis('off')

    # (d) Decomposed Error Map
    axes[3].imshow(ct_slice, cmap='gray', alpha=0.45)
    axes[3].imshow(error_overlay)
    axes[3].set_title('(d) Decomposed Error Map', fontsize=12, pad=8, weight='semibold')
    axes[3].axis('off')

    # Legends: Organ Classes + 4-Color Error Legend
    organ_handles = [
        Patch(facecolor=np.array(SYNAPSE_COLORS[i]) / 255.0, label=CLASS_NAMES[i])
        for i in range(1, num_classes)
    ]
    error_handles = [
        Patch(facecolor=[0.0, 0.85, 0.0], label='True Positive'),
        Patch(facecolor=[0.90, 0.0, 0.0], label='False Negative'),
        Patch(facecolor=[0.95, 0.90, 0.0], label='False Positive'),
        Patch(facecolor=[0.85, 0.0, 0.85], label='Inter-class Confusion')
    ]

    # Legend 1: Organ classes
    leg1 = fig.legend(
        handles=organ_handles,
        loc='lower center',
        ncol=8,
        fontsize=9,
        frameon=True,
        title='Organ Annotations',
        title_fontsize=9.5,
        bbox_to_anchor=(0.5, -0.06)
    )

    # Legend 2: Error decomposition
    leg2 = fig.legend(
        handles=error_handles,
        loc='lower center',
        ncol=4,
        fontsize=9,
        frameon=True,
        title='Pixel-Level Error Breakdown',
        title_fontsize=9.5,
        bbox_to_anchor=(0.5, -0.16)
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)

    # Save Vector PDF and High-Res PNG
    pdf_path = output_path / "figure2_qualitative.pdf"
    png_path = output_path / "figure2_qualitative.png"
    fig.savefig(pdf_path, bbox_inches='tight', dpi=dpi)
    fig.savefig(png_path, bbox_inches='tight', dpi=dpi)
    plt.close(fig)

    print(f"✓ Publication Figure 2 saved to:")
    print(f"  • Vector PDF: {pdf_path}")
    print(f"  • 300 DPI PNG: {png_path}")
    print(f"  • Individual Panels: {output_path / 'fig2_*.png'}")
    return pdf_path, png_path
