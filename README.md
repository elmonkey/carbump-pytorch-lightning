# Carbump-Pytorch-Lightning

This is a **new, upgraded version** of Carbump implemented with **PyTorch** and [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/).

Binary collision detection from object-track time series (per-frame `.pkl7` annotations). The model uses a GRU plus temporal and spatial relational modules.

**Author:** [Carlos Torres](https://github.com/elmonkey) · [torrescarlos.com](http://torrescarlos.com/about) 

**Contact:** [gmail](mailto:carlos.torres.eee@gmail.com)

---

## Clone and setup

```bash
git clone https://github.com/elmonkey/carbump-pytorch-lightning.git
cd carbump-pytorch-lightning
```

**Conda (recommended):**

```bash
conda env create -f environment.yml
conda activate carbump
```

Or install with pip:

```bash
pip install -r requirements.txt
```

Configure paths via environment variables or CLI (see [Training](#training) and [Data](#data)).

---

## Training

Set input/output paths via environment or arguments:

```bash
export INPUT_ANNOTATIONS_DIRECTORY=/path/to/annotations
export INPUT_VIDEOS_DIRECTORY=/path/to/videos
export OUTPUT_DIRECTORY=/path/to/output
python train.py
```

Or pass them explicitly:

```bash
python train.py --annotations_dir $INPUT_ANNOTATIONS_DIRECTORY --videos_dir $INPUT_VIDEOS_DIRECTORY --output_dir $OUTPUT_DIRECTORY [--batch_size 4] [--epochs 50]
```

- **`INPUT_ANNOTATIONS_DIRECTORY`** / **`--annotations_dir`** – Directory containing one subfolder per sequence, each with per-frame `.pkl7` files.
- **`INPUT_VIDEOS_DIRECTORY`** / **`--videos_dir`** – Directory containing one subfolder per sequence (same names as in annotations), with video files.
- **`OUTPUT_DIRECTORY`** / **`--output_dir`** – Where to save checkpoints and the train/val/test split file (default: `output`).
- **`SPLIT_FILE`** / **`--split_file`** – Optional path to an existing train/val/test split `.pkl`. If unset, a new split is generated and written under `OUTPUT_DIRECTORY`.
- **`--batch_size`**, **`--epochs`**, **`--window_width`**, **`--lr`**, **`--save_every`**, **`--workers`** – Optional overrides.

---

## Project layout

### Project structure

```
carbump-pytorch-lightning/
├── config.py              # Path and training config (env: INPUT_* / OUTPUT_* / SPLIT_FILE)
├── environment.yml        # Conda environment
├── helpers.py             # Data and bbox/event helpers
├── pickledic_utils.py     # Pickle I/O utilities
├── requirements.txt       # Pip dependencies
├── train.py               # Training entry point
├── train_dataset_dir.py   # Re-exports path config
├── train_val_test_set_generation.py
└── src/
    ├── datamodule.py      # Lightning DataModule
    ├── dataset.py         # Dataset and collate
    ├── lightning_module.py
    ├── model.py           # CollisionNet
    └── utils_misc.py
```

Checkpoints and the generated split file are written to `OUTPUT_DIRECTORY` (default `output/`) at runtime.

### Key files

| Path | Description |
|------|-------------|
| `train.py` | Lightning training entry point |
| `config.py` | Training and data config |
| `src/model.py` | CollisionNet (device-agnostic, vectorized temporal indexing) |
| `src/lightning_module.py` | Lightning module (loss and metrics) |
| `src/datamodule.py` | DataModule (dataset setup and dataloaders) |
| `src/dataset.py` | Dataset and collate |
| `helpers.py`, `pickledic_utils.py` | Data and bbox/event helpers |
| `train_dataset_dir.py` | Re-exports path config (see `config.py`) |
| `train_val_test_set_generation.py` | Train/val/test split generation |

---

## Data

Paths are configured via **`INPUT_ANNOTATIONS_DIRECTORY`**, **`INPUT_VIDEOS_DIRECTORY`**, **`OUTPUT_DIRECTORY`**, and optionally **`SPLIT_FILE`** (environment or CLI). No hardcoded paths are assumed.

### Directory layout

- **`INPUT_ANNOTATIONS_DIRECTORY`** – Top-level directory containing one subfolder per sequence; each subfolder holds per-frame `.pkl7` annotation files.
- **`INPUT_VIDEOS_DIRECTORY`** – Top-level directory containing one subfolder per sequence (same names as in annotations); each subfolder holds the corresponding video file(s).
- **`OUTPUT_DIRECTORY`** – Checkpoints and the generated split file (e.g. `split.pkl`) are written here.

### Dataset structure (train and test)

Splits are **by sequence** (folder), not by frame. All sequences under `INPUT_ANNOTATIONS_DIRECTORY` that have enough frames and valid `.pkl7` files are shuffled and split:

| Split   | Default ratio | Description |
|--------|----------------|-------------|
| **Train**   | 70% | Sequences used for training. |
| **Validation** | 20% | Sequences used for validation (early stopping, metrics). |
| **Test**  | 10% | Sequences held out for final evaluation. |

- **Split file** – If `SPLIT_FILE` is not set, `train_val_test_set_generation.py` builds a new split and writes it under `OUTPUT_DIRECTORY` (e.g. `split.pkl`). The pickle contains:
  - `train_set_annotation`, `valid_set_annotation`, `test_set_annotation` – paths to annotation subfolders.
  - `train_set_video`, `valid_set_video`, `test_set_video` – paths to the matching video subfolders.
  - `train_set_name`, `validation_set_name`, `test_set_name` – sequence names (folder basenames).
- **Same layout everywhere** – Train/val/test use the same directory layout; only which sequence folders belong to which split changes. Each sequence folder in annotations has the same name as the corresponding folder in videos.

Example layout after a split is generated:

```
INPUT_ANNOTATIONS_DIRECTORY/     INPUT_VIDEOS_DIRECTORY/
├── seq_001/                    ├── seq_001/
│   ├── frame_000001.pkl7       │   └── video.mp4
│   └── ...                     ├── seq_002/
├── seq_002/                    │   └── ...
└── ...                         └── ...

split.pkl → { train: [seq_001, ...], valid: [...], test: [...] }
```

### Images (video frames)

- One video per sequence under **`INPUT_VIDEOS_DIRECTORY`**. Frames are not stored as separate image files; the pipeline expects **per-frame annotation files** (`.pkl7`) that reference `frame_img_shape` and optionally masks. Video files are used for visualization and evaluation, not as direct model input—the model is fed **object track features** derived from the annotations.

### Annotations (per-frame `.pkl7`)

Each frame has one pickle file (e.g. `frame_000001.pkl7`) containing a dictionary with:

| Key | Description |
|-----|-------------|
| `obj_ids` | 1D array of object/track IDs (integer per detection). |
| `obj_classes` | Per-object class: shape `[n_objs]` (class index) or `[n_objs, n_classes]` (one-hot). Typically MSCOCO-style; reduced to 8 classes (background, person, car, motorcycle, bus, truck, traffic light, stop sign). |
| `obj_bboxes` | Bounding boxes: shape `[n_objs, 4]` or `[n_objs, 5]`. Format `(x0, y0, x1, y1)` or with a 5th confidence score. In image coordinates (e.g. col0, row0, col1, row1). |
| `obj_events` | Optional. List of length `n_objs`; each element is a list of event dicts with `event_id`, `event_type`, `other_objs` (set of object IDs involved in the pairwise event, e.g. collision). |
| `frame_img_shape` | Image size for the frame, e.g. `(height, width)` or `(height, width, 3)`. |
| `frame_num` | Optional frame number. |
| `fcis_masks` | Optional instance masks (e.g. for mask-based features). |
| `fcis_dets` | Optional list of `(objclass, detscore, bbox, maskshape, trackidx)`. |

The dataset loader builds **tracklets** from these per-frame detections (same `obj_ids` across frames) and computes features (centroid, velocity, size, class, etc.) and **pairwise event labels** from `obj_events` for training.

---

## Pushing to GitHub

To update the repo ([elmonkey/carbump-pytorch-lightning](https://github.com/elmonkey/carbump-pytorch-lightning)):

```bash
git add -A
git commit -m "Your message"
git push -u origin master
```

If the repo uses `main` as the default branch:

```bash
git push -u origin master:main
```

---

## TODO

1. Create a new and updated dataset for car collisions that is publicly available.
2. Add new use-case datasets for pairwise interactions.
3. Create a pairwise annotation interface that uses **Ultralytics YOLO** or **RF-DETR** for detection, with **StrongSORT**, **OC-SORT**, **DeepSORT**, or **ByteTrack** for tracking, to produce tracklets and export annotations in the `.pkl7` format above.

---

### Cite
```
@inproceedings{paul2020complex,
  title={Complex pairwise activity analysis via instance level evolution reasoning},
  author={Paul, Sudipta and Torres, Carlos and Chandrasekaran, Shivkumar and Roy-Chowdhury, Amit K},
  booktitle={ICASSP 2020-2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={2378--2382},
  year={2020},
  organization={IEEE}
}
```
