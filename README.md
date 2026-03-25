# Forest Damage (Semantic Segmentation)

This project performs **multi-class semantic segmentation** to classify forest crown condition in open high-resolution aerial imagery. The goal is to detect and segment forest degradation types, including:

- `healthy` canopy
- `partial dieback`
- `dead / dried` canopy
- `background` (not-affected / other)

The main implementation is contained in `project.ipynb`, including:

- preprocessing from raster/label TIFFs to a training-ready dataset
- a custom **U-Net** baseline
- **U-Net + MiT (SegFormer backbone)** variants
- evaluation (mIoU, per-class IoU, per-class F1) and visualizations
- experiment tasks (tile-size sweep and loss-function comparisons)

---

## Project Structure

In this repository you have:

- `project.ipynb`: the full end-to-end notebook

The notebook expects (and writes) data mostly under **Google Drive** paths like:

- `drive/MyDrive/data/...`

---

## Class Definitions

The segmentation problem has **4 classes** (class id in brackets):

- `0` = `background`
- `1` = `healthy`
- `2` = `partial dieback`
- `3` = `dead`

The notebook uses these class names consistently for metrics, plots, and label-map decoding.

---

## Data Inputs (TIFFs) and Label Map Creation

The pipeline starts from raster inputs (read with `rasterio`) and a **color-coded mask**:

- Ortho imagery TIFF (multi-band)
- A label/mask TIFF where labels are derived from an RGB-coded mask

### RGB mask -> class id label map

The notebook converts the RGB-coded mask (3-channel mask) into a **single-channel label map** by mapping each unique RGB triplet to a class id (`0..3`). After conversion, the label map is saved as a 1-band TIFF (and later cropped to match the ortho dimensions).

### Cropping / alignment

Because imagery and masks may differ in size, the notebook crops the label map to match the ortho crop (and writes outputs like `label_map_cut.tif` with `nodata=255` during intermediate steps).

---

## Feature Engineering (10-channel Input)

### Band normalization

Ortho imagery bands are normalized into `[0, 1]` by dividing by `65535.0` (the source bands are treated as 16-bit).

The notebook treats the 7 raw bands as:

- `red_rgb`, `green_rgb`, `blue_rgb`
- `green_ms`, `red_ms`, `rededge`
- `nir`

### NDI (Normalized Difference Indices)

Additionally, the notebook computes **3 NDI channels** from multispectral channels using:

`NDI(a, b) = (a - b) / (a + b + eps)`

The created NDI channels are:

- `NDI_edge-red`
- `NDI_red-NIR`
- `NDI_red-green`

### Final tensor layout

The final input tensor is:

- `image_full`: shape `(10, H, W)` = `7 bands + 3 NDI`

The dtype is stored as `float16` after concatenation (later patch datasets are cast to `float32`).

---

## Patching & Train/Val/Test Splits

The training pipeline converts the full image into patch datasets.

### Patch hyperparameters

Default configuration used for the main baseline training:

- `tile_size` = `256`
- `stride_factor` = `1.0` (so `stride = 256`)
- `min_valid_ratio` = `0.3`  
  Only keep patches where at least 30% of pixels are non-background (`label > 0`).
- `val_ratio` = `0.20`
- `test_ratio` = `0.15`
- `random_seed` = `42`

### Stratified split (dead-pixel ratio)

To reduce class imbalance, the notebook stratifies patches using the **dead pixel ratio**:

- `dead_ratio = mean(patch_mask == 3)`
- patches are binned by quartiles of `dead_ratio`
- `train_test_split(..., stratify=...)` is used to sample `train`, `val`, and `test`

### Saved patch format

Patches are saved as `.npy` files on disk with this structure:

- `.../<split>/images/<index>.npy`
- `.../<split>/masks/<index>.npy`

where:

- images: `(10, H, W)` float arrays
- masks: `(H, W)` int label arrays

The default baseline patch root in the notebook is:

- `drive/MyDrive/data/patches`

---

## PyTorch Dataset Contract

`ForestDataset` loads split directories like:

- `<split_dir>/images/*.npy`
- `<split_dir>/masks/*.npy`

It returns:

- `img`: `float32`, shape `(10, H, W)`
- `lbl`: `int64`, shape `(H, W)`

The loader uses:

- `batch_size=4` for the main baseline training
- `shuffle=True` for training, `shuffle=False` for val/test

---

## Models

### 1) Baseline: Custom U-Net

The baseline model is a custom U-Net implemented in the notebook:

- Encoder uses `DoubleConv` blocks + `MaxPool2d(2)`
- Bottleneck: `DoubleConv(features[-1], features[-1]*2)`
- Decoder uses `ConvTranspose2d` upsampling + skip connections
- Final classifier: `1x1 conv` producing `num_classes=4` logits per pixel

Default U-Net configuration:

- `in_channels=10`
- `num_classes=4`
- `features=[16, 32, 64, 128]`

### 2) UNet + MiT (SegFormer backbones)

The notebook also trains **U-Net style models** with transformer-based encoders from `segmentation_models_pytorch`:

- `encoder_name = 'mit_b1'` (MiT-B1)
- `encoder_name = 'mit_b0'` (MiT-B0)

Both variants use:

- `in_channels=10`
- `num_classes=4`

---

## Loss Functions & Optimization

### Baseline loss

- `nn.CrossEntropyLoss()`

### Optimizer & scheduler

- `torch.optim.AdamW` with `weight_decay=1e-4`
- `torch.optim.lr_scheduler.CosineAnnealingLR(T_max=NUM_EPOCHS)`

Main baseline training defaults:

- `NUM_EPOCHS = 50`
- `BATCH_SIZE = 4`
- `LR = 1e-4`

### Additional experiment losses (Task 5)

For later experiments the notebook compares:

- standard CE baseline
- **weighted CE** (inverse-frequency class weights computed from the train split)
- **Focal Loss**:
  - `gamma = 2.0`
  - `alpha = class_weights` (optional class weighting applied per target pixel)

---

## Evaluation Metrics

The notebook computes a confusion matrix over predicted vs. target labels, enabling:

- **Per-class IoU**
- **Mean IoU (mIoU)**
- **Per-class F1-score**

Implementation details:

- Predictions are computed with `argmax` over class logits
- Confusion matrix is updated using flattened numpy arrays

The evaluation outputs both a compact report and plots (confusion matrix figures and predictions).

It also includes a **boundary IoU** computation (restricted to boundary pixels):

- boundary pixels are derived via dilation/erosion difference
- IoU is computed only on boundary regions per class

---

## Key Results (Baseline U-Net)

After training the custom U-Net with CE loss, the notebook reports **test set** per-class IoU and F1:

- `background`: IoU `0.7669`, F1 `0.8681`
- `healthy`: IoU `0.7917`, F1 `0.8837`
- `partial dieback`: IoU `0.6552`, F1 `0.7917`
- `dead`: IoU `0.6043`, F1 `0.7533`
- `mIoU`: `0.7045`

---

## Experiment Tasks

### Task 3.1: Per-class comparison + confusion/boundary analysis

The notebook compares models at evaluation time (including per-class IoU/F1 tables, confusion matrices, and boundary IoU restricted to crown boundaries).

### Task 4A/B: Tile size sweep at native resolution

The notebook runs a tile-size experiment comparing:

- `tile128_native` (native tile size = 128)
- `tile256_native` (native tile size = 256)
- `tile512_native` (native tile size = 512)

It patches the image at each native tile size, then trains the baseline U-Net and evaluates on the test split.

An excerpt of reported values:

- `tile128_native`:
  - best validation mIoU: `0.701196`
  - test mIoU: `0.698211`
- `tile256_native`:
  - best validation mIoU: `0.669095`
  - test mIoU: `0.714184`

The results highlight that **tile size affects performance**, but class-specific behavior (especially `partial dieback`) depends strongly on spatial detail.

### Task 4C: Resolution downsampling ablation (high-level finding)

The notebook includes an ablation where **reducing image resolution** significantly degrades segmentation quality, especially for:

- `partial dieback` (needs fine spatial detail and crown boundary information)

The conclusion drawn in the notebook:

- spatial resolution is more critical than increasing contextual window size

### Task 5: Loss-function comparisons

The notebook evaluates (at `native_tile_size=256`, `output_size=256`):

- `task5_ce_baseline`
- `task5_weighted_ce`
- `task5_focal`

and prints a summary DataFrame containing:

- `test_mIoU`
- IoU for `healthy`, `partial`, and `dead`

---

## Reproducibility / Running the Notebook

1. Use a GPU-enabled environment (the notebook uses CUDA if available).
2. Ensure `segmentation_models_pytorch` is installed (the notebook runs `!pip install segmentation_models_pytorch`).
3. Provide the required TIFF inputs in the expected paths (the notebook uses paths under `drive/MyDrive/data/`):
   - `ortho_cut.tif`
   - `label_map_cut.tif`
   - (and intermediate/raw TIFFs earlier in the notebook for mask conversion/cropping)
4. Execute `project.ipynb` top-to-bottom in a notebook environment that supports:
   - `google.colab.drive.mount`

---

## Outputs Generated by the Notebook

The notebook saves various artifacts to Google Drive, including:

- model checkpoints:
  - `drive/MyDrive/data/unet_best.pth`
  - `drive/MyDrive/data/unet_mit_b1_best.pth`
  - `drive/MyDrive/data/unet_mit_b0_best.pth`
- training curves:
  - `drive/MyDrive/data/training_curves_unet.png`
  - `drive/MyDrive/data/training_curves_unet_mit_b1.png`
  - `drive/MyDrive/data/training_curves_unet_mit_b0.png`
- predictions:
  - `drive/MyDrive/data/unet_predictions.png`
  - `drive/MyDrive/data/unet_mit_b1_predictions.png`
  - `drive/MyDrive/data/unet_mit_b0_predictions.png`
- analysis plots:
  - `drive/MyDrive/data/task3_confusion_matrices.png`
  - `drive/MyDrive/data/task3_boundary_iou.png`
  - `drive/MyDrive/data/task3_per_class_metrics.png`

---

## Notes / Limitations

- The notebook is designed around **Google Colab + Google Drive** paths.
- Patch splitting uses **dead-pixel ratio** stratification; other class-imbalance strategies could be explored.
- Label creation depends on exact RGB->class mapping for the mask encoding; mismatched color codes will break decoding.

