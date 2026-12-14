"""Export all 6 publication-quality EDA figures (.png) and the 25-class summary CSV."""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

EDA_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EDA_DIR.parent
FIG_DIR = EDA_DIR / "figures"
DATA_DIR = EDA_DIR / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15,
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
})

stats_df = pd.read_csv(REPO_ROOT / "Data_Preprocessing" / "dataset_stats.csv")
class_map_df = pd.read_csv(REPO_ROOT / "Data_Preprocessing" / "class_mapping.csv")
class_map_25 = pd.read_csv(REPO_ROOT / "models" / "v1_25class" / "class_mapping_25.csv")
boxes_df = pd.read_csv(DATA_DIR / "eda_boxes_6845.csv")
images_df = pd.read_csv(DATA_DIR / "eda_images_5128.csv")

# ------------------------------------------------------------------------------
# Figure 1: Class Imbalance Across Splits (28 classes)
# ------------------------------------------------------------------------------
cb_df = stats_df[stats_df["section"] == "class_breakdown"].copy()
split_box_totals = cb_df.groupby("split")["boxes"].sum().to_dict()
cb_df["pct_in_split"] = cb_df.apply(lambda r: (r["boxes"] / split_box_totals[r["split"]]) * 100.0, axis=1)
pivot_boxes = cb_df.pivot(index="class_name", columns="split", values="boxes").fillna(0)
pivot_pct = cb_df.pivot(index="class_name", columns="split", values="pct_in_split").fillna(0)
sort_order = pivot_boxes["train"].sort_values(ascending=True).index
pivot_pct_sorted = pivot_pct.loc[sort_order]
pivot_boxes_sorted = pivot_boxes.loc[sort_order]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 12), sharey=True)
y_indices = np.arange(len(sort_order))
bar_height = 0.26
ax1.barh(y_indices + bar_height, pivot_pct_sorted["train"], height=bar_height, label=f"Train ({split_box_totals['train']:,} boxes)", color="#2b5c8f", alpha=0.9)
ax1.barh(y_indices, pivot_pct_sorted["val"], height=bar_height, label=f"Val ({split_box_totals['val']:,} boxes)", color="#e27c38", alpha=0.9)
ax1.barh(y_indices - bar_height, pivot_pct_sorted["test"], height=bar_height, label=f"Test ({split_box_totals['test']:,} boxes)", color="#469b67", alpha=0.9)
ax1.set_yticks(y_indices)
ax1.set_yticklabels(sort_order, fontweight="semibold")
ax1.set_xlabel("Proportion Within Split (%)", fontweight="bold")
ax1.set_title("Relative Box Distribution: Train vs. Val vs. Test", fontweight="bold", pad=12)
ax1.axvline(100.0 / 28, color="red", linestyle=":", linewidth=1.5, label="Uniform (~3.57%)")
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)

bars_count = ax2.barh(y_indices, pivot_boxes_sorted["train"], height=0.65, color="#3470a3", alpha=0.85)
ax2.axvline(100, color="#d9534f", linestyle="--", linewidth=1.8, label="Low Data Warning (< 100 boxes)")
ax2.axvline(200, color="#f0ad4e", linestyle="--", linewidth=1.8, label="Moderate Threshold (200 boxes)")
for bar in bars_count:
    w = bar.get_width()
    ax2.text(w + 4, bar.get_y() + bar.get_height() / 2.0, f"{int(w)}", va="center", ha="left", fontsize=9)
ax2.set_xlabel("Absolute Bounding Box Count (Train Split)", fontweight="bold")
ax2.set_title("Train Box Sample Sizes & Vigilance Thresholds", fontweight="bold", pad=12)
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)
plt.suptitle("SECTION 1: CLASS IMBALANCE EVALUATION & STRATIFIED SPLIT INTEGRITY (28 CLASSES)", fontsize=15, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG_DIR / "01_class_imbalance_splits.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------------------
# Figure 2: Bounding Box Geometry, Scale & Over-bounding Audit
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.25)
ax1, ax2, ax3, ax4 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

sns.histplot(boxes_df["norm_area"], bins=50, kde=True, ax=ax1, color="#2b5c8f", edgecolor="black", alpha=0.6)
pct_small = (boxes_df["norm_area"] < 0.04).mean() * 100
pct_large = (boxes_df["norm_area"] > 0.30).mean() * 100
ax1.axvline(0.04, color="#e27c38", linestyle="--", linewidth=2, label=f"Small (<0.04): {pct_small:.1f}%")
ax1.axvline(0.30, color="#d9534f", linestyle="--", linewidth=2, label=f"Large (>0.30): {pct_large:.1f}%")
ax1.axvline(boxes_df["norm_area"].median(), color="green", linestyle="-", linewidth=2, label=f"Median = {boxes_df['norm_area'].median():.3f}")
ax1.set_title("Relative Bounding Box Area Distribution", fontweight="bold")
ax1.set_xlabel("Normalized Area (w * h)")
ax1.set_ylabel("Bounding Box Count")
ax1.legend(loc="upper right", frameon=True, facecolor="white")

ar_clipped = np.clip(boxes_df["aspect_ratio"], 0.1, 4.0)
sns.histplot(ar_clipped, bins=45, kde=True, ax=ax2, color="#469b67", edgecolor="black", alpha=0.6)
ax2.axvline(1.0, color="red", linestyle="-", linewidth=2, label="Square (1:1)")
ax2.axvline(0.5, color="#e27c38", linestyle=":", linewidth=1.8, label="Tall (1:2)")
ax2.axvline(2.0, color="#2b5c8f", linestyle=":", linewidth=1.8, label="Wide (2:1)")
ax2.set_title("Aspect Ratio Distribution (width / height)", fontweight="bold")
ax2.set_xlabel("Aspect Ratio (w / h)")
ax2.set_ylabel("Bounding Box Count")
ax2.legend(loc="upper right", frameon=True, facecolor="white")

hb = ax3.hexbin(boxes_df["norm_w"], boxes_df["norm_h"], gridsize=35, cmap="YlOrRd", mincnt=1, edgecolors="none")
plt.colorbar(hb, ax=ax3, label="Box Density")
x_ref = np.linspace(0.05, 1.0, 100)
ax3.plot(x_ref, x_ref, color="black", linestyle="--", linewidth=1.5, label="1:1 Ratio")
overbound_cnt = (boxes_df["norm_area"] > 0.85).sum()
overbound_pct = (boxes_df["norm_area"] > 0.85).mean() * 100
ax3.fill_between([0.85, 1.0], [0.85, 0.85], [1.0, 1.0], color="red", alpha=0.15, label=f"Over-bounding (>85%): {overbound_cnt} ({overbound_pct:.1f}%)")
ax3.set_xlim(0, 1.02)
ax3.set_ylim(0, 1.02)
ax3.set_title("Normalized Box Width vs. Height Density", fontweight="bold")
ax3.set_xlabel("Normalized Width")
ax3.set_ylabel("Normalized Height")
ax3.legend(loc="upper left", frameon=True, facecolor="white")

class_median_area = boxes_df.groupby("class_name")["norm_area"].median().sort_values()
focus_classes = class_median_area.head(5).index.tolist() + class_median_area.tail(5).index.tolist()
palette_focus = ["#469b67"] * 5 + ["#d9534f"] * 5
sns.boxplot(data=boxes_df[boxes_df["class_name"].isin(focus_classes)], x="norm_area", y="class_name", order=focus_classes, palette=palette_focus, ax=ax4, orient="h", fliersize=2)
ax4.axvline(0.5, color="gray", linestyle="--", linewidth=1.2)
ax4.set_title("Class Scale: Top 5 Smallest (Green) vs. Top 5 Largest (Red)", fontweight="bold")
ax4.set_xlabel("Normalized Area")
ax4.set_ylabel("Food Class Name")

plt.suptitle("SECTION 2: BOUNDING BOX GEOMETRY, SCALE & OVER-BOUNDING AUDIT", fontsize=15, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG_DIR / "02_bbox_geometry_scale.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------------------
# Figure 3: Spatial Center Bias & Coordinate Density
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(18, 8))
gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.2, 0.9, 0.9], wspace=0.3)
ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

hb = ax1.hexbin(boxes_df["x_center"], boxes_df["y_center"], gridsize=38, cmap="inferno", mincnt=1, edgecolors="none")
plt.colorbar(hb, ax=ax1, fraction=0.046, pad=0.04, label="Box Center Density")
for v in (1 / 3, 2 / 3):
    ax1.axvline(v, color="cyan", linestyle="--", alpha=0.7, linewidth=1.2)
    ax1.axhline(v, color="cyan", linestyle="--", alpha=0.7, linewidth=1.2)
ax1.add_patch(patches.Rectangle((0.25, 0.25), 0.5, 0.5, linewidth=2, edgecolor="#00ffcc", facecolor="none", linestyle="--", label="Central 50% Zone"))
ax1.set_xlim(0, 1)
ax1.set_ylim(1, 0)
ax1.set_title("2D Spatial Heatmap of Box Centers", fontweight="bold")
ax1.set_xlabel("Normalized X [0, 1]")
ax1.set_ylabel("Normalized Y [0, 1] (Origin Top-Left)")
ax1.legend(loc="lower left", frameon=True, facecolor="black", labelcolor="white")

sns.kdeplot(boxes_df["x_center"], ax=ax2, color="#2b5c8f", fill=True, label="X_center KDE", linewidth=2)
sns.kdeplot(boxes_df["y_center"], ax=ax2, color="#e27c38", fill=True, label="Y_center KDE", linewidth=2)
ax2.axhline(1.0, color="gray", linestyle=":", label="Uniform Ref")
ax2.axvline(0.5, color="red", linestyle="--", alpha=0.6, label="Center (0.5)")
ax2.set_xlim(0, 1)
ax2.set_title("Marginal Density of Box Centers", fontweight="bold")
ax2.legend(loc="upper right", frameon=True, facecolor="white")

bins = [0, 1 / 3, 2 / 3, 1.0]
grid_counts, _, _ = np.histogram2d(boxes_df["y_center"], boxes_df["x_center"], bins=[bins, bins])
grid_pct = (grid_counts / len(boxes_df)) * 100.0
sns.heatmap(grid_pct, annot=True, fmt=".1f", cmap="Blues", cbar=False, ax=ax3, xticklabels=["Left", "Center", "Right"], yticklabels=["Top", "Center", "Bottom"], annot_kws={"fontsize": 14, "fontweight": "bold"})
ax3.set_title("3x3 Spatial Grid Center Allocation (%)", fontweight="bold")

plt.suptitle("SECTION 3: SPATIAL CENTER BIAS & COORDINATE DENSITY EVALUATION", fontsize=15, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(FIG_DIR / "03_spatial_center_bias.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------------------
# Figure 4: Co-occurrence Matrix & Top Meal Combos
# ------------------------------------------------------------------------------
img_classes_map = boxes_df.groupby("image")["class_name"].apply(lambda s: sorted(list(set(s)))).to_dict()
multi_class_imgs = {im: cls for im, cls in img_classes_map.items() if len(cls) >= 2}
all_classes = sorted(class_map_df["class_name"].unique())
class_to_idx = {c: i for i, c in enumerate(all_classes)}
cooc_matrix = np.zeros((len(all_classes), len(all_classes)), dtype=int)
pair_counter: Counter[tuple[str, str]] = Counter()
for cls_list in multi_class_imgs.values():
    for i in range(len(cls_list)):
        for j in range(i + 1, len(cls_list)):
            c1, c2 = cls_list[i], cls_list[j]
            cooc_matrix[class_to_idx[c1], class_to_idx[c2]] += 1
            cooc_matrix[class_to_idx[c2], class_to_idx[c1]] += 1
            pair_counter[(c1, c2)] += 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10), gridspec_kw={"width_ratios": [1.3, 0.7]})
cooc_df = pd.DataFrame(cooc_matrix, index=all_classes, columns=all_classes)
mask = np.triu(np.ones_like(cooc_matrix, dtype=bool))
sns.heatmap(cooc_df, mask=mask, cmap="YlGnBu", cbar=True, ax=ax1, linewidths=0.5, linecolor="#f0f0f0", cbar_kws={"label": "Co-occurrence Image Frequency"})
ax1.set_title("Co-occurrence Heatmap of 28 Food Classes", fontweight="bold", pad=12)
ax1.tick_params(axis="both", labelsize=9)

top_15_pairs = pair_counter.most_common(15)
pair_names = [f"{p[0]} + {p[1]}" for p, _ in top_15_pairs]
pair_counts = [cnt for _, cnt in top_15_pairs]
y_pos = np.arange(len(pair_names))
bars = ax2.barh(y_pos, pair_counts, color="#3470a3", alpha=0.85, height=0.65)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(pair_names, fontweight="semibold", fontsize=10)
ax2.invert_yaxis()
for bar in bars:
    w = bar.get_width()
    ax2.text(w + 0.6, bar.get_y() + bar.get_height() / 2.0, f"{int(w)} imgs", va="center", ha="left", fontsize=9, fontweight="bold")
ax2.set_xlabel("Co-occurring Image Count", fontweight="bold")
ax2.set_title("Top 15 Most Common Food Pairings (Meal Combos)", fontweight="bold", pad=12)

plt.suptitle("SECTION 4: CO-OCCURRENCE STRUCTURE & CONTEXT BIAS AUDIT", fontsize=15, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(FIG_DIR / "04_cooccurrence_meal_combos.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------------------
# Figure 5: Image Quality, Resolution & Illumination
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.25)
ax1, ax2, ax3, ax4 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

sns.scatterplot(data=images_df, x="width", y="height", hue="split", palette={"train": "#2b5c8f", "val": "#e27c38", "test": "#469b67"}, alpha=0.6, s=25, ax=ax1)
ax1.axvline(640, color="gray", linestyle="--", linewidth=1.2, label="YOLO Canonical (640px)")
ax1.axhline(640, color="gray", linestyle="--", linewidth=1.2)
ax1.set_title("Original Image Resolution Scatter (Width vs. Height)", fontweight="bold")
ax1.legend(loc="upper left", frameon=True, facecolor="white")

sns.histplot(images_df["brightness"], bins=50, kde=True, ax=ax2, color="#e27c38", edgecolor="black", alpha=0.6)
dark_pct = (images_df["brightness"] < 85).mean() * 100
bright_pct = (images_df["brightness"] > 170).mean() * 100
ax2.axvline(85, color="#2b5c8f", linestyle="--", linewidth=2, label=f"Underexposed (<85): {dark_pct:.1f}%")
ax2.axvline(170, color="#d9534f", linestyle="--", linewidth=2, label=f"Overexposed (>170): {bright_pct:.1f}%")
ax2.axvline(images_df["brightness"].mean(), color="black", linestyle="-", linewidth=2, label=f"Mean = {images_df['brightness'].mean():.1f}")
ax2.set_xlim(0, 255)
ax2.set_title("Mean Image Brightness Distribution", fontweight="bold")
ax2.legend(loc="upper left", frameon=True, facecolor="white")

sns.histplot(images_df["contrast"], bins=45, kde=True, ax=ax3, color="#469b67", edgecolor="black", alpha=0.6)
low_contrast_pct = (images_df["contrast"] < 40).mean() * 100
ax3.axvline(40, color="#d9534f", linestyle="--", linewidth=2, label=f"Low Contrast (<40): {low_contrast_pct:.1f}%")
ax3.axvline(images_df["contrast"].mean(), color="black", linestyle="-", linewidth=2, label=f"Mean = {images_df['contrast'].mean():.1f}")
ax3.set_title("Image Contrast Distribution (Grayscale Std Dev)", fontweight="bold")
ax3.legend(loc="upper right", frameon=True, facecolor="white")

hb = ax4.hexbin(images_df["brightness"], images_df["contrast"], gridsize=35, cmap="viridis", mincnt=1, edgecolors="none")
plt.colorbar(hb, ax=ax4, label="Image Density")
ax4.axvline(128, color="white", linestyle=":", alpha=0.8)
ax4.axhline(60, color="white", linestyle=":", alpha=0.8)
ax4.set_title("Brightness vs. Contrast Joint Distribution", fontweight="bold")

plt.suptitle("SECTION 5: INPUT IMAGE QUALITY, RESOLUTION & ILLUMINATION AUDIT", fontsize=15, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG_DIR / "05_image_quality_illumination.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------------------
# Figure 6 & CSV: 28 -> 25 Merged Class Distribution Analysis
# ------------------------------------------------------------------------------
old_to_new: dict[str, str] = {}
for _, row in class_map_25.iterrows():
    for old_name in str(row["old_class_names"]).split(";"):
        old_to_new[old_name.strip()] = str(row["class_name"])

boxes_25 = boxes_df.copy()
boxes_25["class_25"] = boxes_25["class_name"].map(old_to_new)

summary_rows = []
for _, row in class_map_25.iterrows():
    cname = str(row["class_name"])
    sub = boxes_25[boxes_25["class_25"] == cname]
    tr_sub = sub[sub["split"] == "train"]
    va_sub = sub[sub["split"] == "val"]
    te_sub = sub[sub["split"] == "test"]
    summary_rows.append({
        "new_id": int(row["new_id"]),
        "class_name": cname,
        "is_merged": bool(row["is_merged"]),
        "merged_from": str(row["old_class_names"]),
        "train_boxes": len(tr_sub),
        "val_boxes": len(va_sub),
        "test_boxes": len(te_sub),
        "total_boxes": len(sub),
        "total_images": sub["image"].nunique(),
        "median_norm_area": round(float(sub["norm_area"].median()), 4),
    })

sum25_df = pd.DataFrame(summary_rows)
sum25_df.to_csv(DATA_DIR / "eda_25class_summary.csv", index=False)

sum25_sorted = sum25_df.sort_values("train_boxes", ascending=True)
fig, ax = plt.subplots(figsize=(13, 10))
colors = ["#d9534f" if m else "#3470a3" for m in sum25_sorted["is_merged"]]
bars = ax.barh(sum25_sorted["class_name"], sum25_sorted["train_boxes"], color=colors, alpha=0.88, height=0.68)
for bar, (_, r) in zip(bars, sum25_sorted.iterrows()):
    w = bar.get_width()
    tag = f"  {int(w)} train ({int(r['total_boxes'])} total) [MERGED: {r['merged_from']}]" if r["is_merged"] else f"  {int(w)} train ({int(r['total_boxes'])} total)"
    ax.text(w + 3, bar.get_y() + bar.get_height() / 2.0, tag, va="center", ha="left", fontsize=9.5, fontweight="bold" if r["is_merged"] else "normal")

ax.axvline(100, color="#e27c38", linestyle="--", linewidth=1.6, label="Minimum Target (100 train boxes)")
ax.set_xlim(0, int(sum25_sorted["train_boxes"].max() * 1.48))
ax.set_xlabel("Train Split Bounding Boxes", fontweight="bold")
ax.set_title("PHASE 1 UPDATE: 25-CLASS DISTRIBUTION AFTER LOOK-ALIKE MEAT MERGE\n(Red = Merged Clusters: chicken & red_meat | Blue = Unchanged Classes)", fontweight="bold", pad=12)
ax.legend(loc="lower right", frameon=True, facecolor="white")
plt.tight_layout()
fig.savefig(FIG_DIR / "06_merged_25class_distribution.png", bbox_inches="tight")
plt.close(fig)

print("Exported all 6 PNG charts to", FIG_DIR)
print("Exported 25-class summary CSV to", DATA_DIR / "eda_25class_summary.csv")
