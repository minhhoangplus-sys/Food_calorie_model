# Exploratory Data Analysis (`EDA/`)

Comprehensive **5-direction Exploratory Data Analysis** on the curated VIPER-FoodNet (VFN) dataset (**5,128 deduplicated images · 6,845 bounding boxes** across official `train` / `val` / `test` splits), extended with the **Phase 1 28 → 25 class merge** analysis.

## Folder Structure

```text
EDA/
├── README.md                          # Visual report & summary of findings
├── vfn_eda.ipynb                      # Full executed Jupyter Notebook (5 EDA directions + YOLO config matrix)
├── data/
│   ├── eda_boxes_6845.csv             # Per-box geometry (normalized coords, area, aspect ratio)
│   ├── eda_images_5128.csv            # Per-image optical audit (resolution, brightness, contrast)
│   └── eda_25class_summary.csv        # Split breakdown & median box scale after 28 -> 25 class merge
├── figures/                           # High-resolution charts (150 DPI)
│   ├── 01_class_imbalance_splits.png
│   ├── 02_bbox_geometry_scale.png
│   ├── 03_spatial_center_bias.png
│   ├── 04_cooccurrence_meal_combos.png
│   ├── 05_image_quality_illumination.png
│   └── 06_merged_25class_distribution.png
└── scripts/                           # Reproducible automation scripts
    ├── build_eda_notebook.py          # Programmatically generates EDA/vfn_eda.ipynb
    ├── execute_notebook.py            # Executes and saves all notebook outputs
    └── export_eda_figures.py          # Exports all 6 PNG charts and eda_25class_summary.csv
```

---

## Key Findings & Visual Summary

### 1. Class Imbalance & Stratified Split Integrity
- **Split Homogeneity:** High Pearson correlation across splits (**Train vs. Val $r = 0.9074$**, **Train vs. Test $r = 0.9632$**) confirms unbiased stratification.
- **Head vs. Tail (28-class baseline):** Dominant classes include `pasta` (349 train boxes), `chips` (310), `fried_rice` (275), `chicken_thigh` (275), and `steak` (255); tail classes under 100 train boxes are `pancake` (95), `waffle` (97), and `carrot` (98).

![Class Imbalance Across Splits](figures/01_class_imbalance_splits.png)

---

### 2. Bounding Box Geometry, Scale & Over-bounding Audit
- **Scale Profile:** **66.40%** large objects ($\text{Area} > 0.30$), **30.66%** medium ($0.04 \le \text{Area} \le 0.30$), and only **2.94%** small ($\text{Area} < 0.04$), with median normalized area **0.4729** — confirming `imgsz = 640` is optimal.
- **Over-bounding Risk for Calorie Estimation:** **889 boxes (13.0%)** cover $> 85\%$ of the frame (capturing plate rims and table background), motivating **MobileSAM instance masks** inside YOLO boxes before area/mass calculation.

![Bounding Box Geometry & Over-bounding](figures/02_bbox_geometry_scale.png)

---

### 3. Spatial Distribution & Photography Center Bias
- **80.35%** of bounding box centers lie within the central 50% square $[0.25, 0.75]^2$, and **72.8%** fall inside the middle $3 \times 3$ grid cell (vs. $< 3\%$ across all four corners combined).
- **Mitigation:** `mosaic = 1.0`, `translate = 0.20`, and `scale = 0.50` during YOLO training prevent false negatives on peripheral side dishes.

![Spatial Center Bias](figures/03_spatial_center_bias.png)

---

### 4. Multi-Item Co-occurrence & Meal Combos
- Top plated pairings include `mashed_potatoes + meat_loaf` (40 images), `fried_egg + fried_rice` (23), `mashed_potatoes + steak` (23), `fried_egg + hash_brown` (21), and `broccoli + chicken_breast` (19).

![Co-occurrence & Meal Combos](figures/04_cooccurrence_meal_combos.png)

---

### 5. Input Image Quality (Resolution, Brightness & Contrast)
- Dominant resolutions are **$550 \times 550$** (27.0%), **$250 \times 250$**, and **$1280 \times 720$**, with mean brightness **133.6** and mean contrast **60.6** (**78.1%** normal lighting, **6.3%** underexposed, **15.6%** bright/white background), guiding `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4` and letterbox resizing.

![Image Quality & Illumination](figures/05_image_quality_illumination.png)

---

### 6. Phase 1 Update: 28 → 25 Class Merge (`chicken` & `red_meat`)
- Merging visually similar cooked meats (`chicken_breast + chicken_thigh` → **`chicken`**; `meat_loaf + pork_chop + steak` → **`red_meat`**) resolves 18% of look-alike meat classification errors and forms two strong head clusters (**`red_meat`: 599 train / 875 total boxes**; **`chicken`: 393 train / 553 total boxes**), raising VFN validation `mAP50-95` from `0.473` to `0.504` (`0.793` on Nutrition5k test after clean-label fine-tuning).
- Full per-class table: [`data/eda_25class_summary.csv`](data/eda_25class_summary.csv).

![25-Class Merged Distribution](figures/06_merged_25class_distribution.png)

---

## Regenerate Figures & Notebook

```bash
python EDA/scripts/export_eda_figures.py
python EDA/scripts/build_eda_notebook.py
python EDA/scripts/execute_notebook.py
```
