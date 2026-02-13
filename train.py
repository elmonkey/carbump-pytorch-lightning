#!/usr/bin/env python
"""
Train collision detection model with PyTorch Lightning.

  conda activate carbump
  export INPUT_ANNOTATIONS_DIRECTORY=/path/to/annotations
  export INPUT_VIDEOS_DIRECTORY=/path/to/videos
  export OUTPUT_DIRECTORY=/path/to/output
  python train.py

Or pass directories explicitly:
  python train.py --annotations_dir ... --videos_dir ... --output_dir ...
"""
import argparse
import os
import logging

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from config import cfg, experim_events_we_care_about_mapping
from src.lightning_module import CarbumpLightningModule
from src.datamodule import CarbumpDataModule

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description="Train Carbump collision model (Lightning)")
    ap.add_argument("--annotations_dir", type=str, default=None, help="INPUT_ANNOTATIONS_DIRECTORY (or set env)")
    ap.add_argument("--videos_dir", type=str, default=None, help="INPUT_VIDEOS_DIRECTORY (or set env)")
    ap.add_argument("--output_dir", type=str, default=None, help="OUTPUT_DIRECTORY for checkpoints and split (or set env)")
    ap.add_argument("--split_file", type=str, default=None, help="Path to train/val/test split pkl (optional)")
    ap.add_argument("--batch_size", type=int, default=4, help="Batch size")
    ap.add_argument("--epochs", type=int, default=None, help="Max epochs (default from config)")
    ap.add_argument("--window_width", type=int, default=None, help="Temporal window (default: config)")
    ap.add_argument("--lr", type=float, default=None, help="Learning rate (default: config)")
    ap.add_argument("--save_every", type=int, default=None, help="Save every N epochs (default: config)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    ap.add_argument("--accelerator", type=str, default="auto")
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--precision", type=str, default="32", help="32 (default), 16-mixed, bf16-mixed for GPU")
    ap.add_argument("--compile", action="store_true", help="Use torch.compile (PyTorch 2+)")
    ap.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping norm (0 = off)")
    args = ap.parse_args()

    annotations_dir = args.annotations_dir or cfg.INPUT_ANNOTATIONS_DIRECTORY
    videos_dir = args.videos_dir or cfg.INPUT_VIDEOS_DIRECTORY
    output_dir = args.output_dir or cfg.OUTPUT_DIRECTORY or "output"
    split_file = args.split_file or cfg.SPLIT_FILE or ""

    if not annotations_dir or not os.path.isdir(annotations_dir):
        raise SystemExit("Set INPUT_ANNOTATIONS_DIRECTORY (env or --annotations_dir) to an existing annotations directory.")
    if not videos_dir or not os.path.isdir(videos_dir):
        raise SystemExit("Set INPUT_VIDEOS_DIRECTORY (env or --videos_dir) to an existing videos directory.")

    window_width = args.window_width if args.window_width is not None else cfg.windowwidth
    epochs = args.epochs if args.epochs is not None else max(1, cfg.num_iters_before_quit // (args.save_every or cfg.models_save_every_N_epochs))
    save_every = args.save_every or cfg.models_save_every_N_epochs
    lr = (args.lr or cfg.LEARNRATE) * args.batch_size

    default_split = os.path.join(output_dir, "split.pkl") if output_dir else ""
    split_path = split_file or default_split
    use_predefined = bool(split_path and os.path.isfile(split_path))

    dm = CarbumpDataModule(
        annotations_dir=annotations_dir,
        videos_dir=videos_dir,
        output_dir=output_dir,
        batch_size=args.batch_size,
        window_width=window_width,
        max_objs=8,
        num_workers=args.workers,
        pad_obj_tensors_to_maxobjs=False,
        use_predefined_split=use_predefined,
        split_file=split_path,
        event_mapping=experim_events_we_care_about_mapping,
        enable_timereverse=cfg.enable_timereverse,
    )
    dm.setup()

    model = CarbumpLightningModule(
        observation_size=dm.observation_size,
        num_event_classes=dm.num_event_classes,
        lr=lr,
        drop_lr_after=cfg.DROPLRAFTER,
        drop_lr_scale=cfg.DROPLRSCALE,
    )
    if args.compile:
        try:
            model.model = torch.compile(model.model)
            log.info("Model compiled with torch.compile")
        except Exception as e:
            log.warning("torch.compile not available: %s", e)

    os.makedirs(output_dir, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir,
        filename="carbump-{epoch:03d}",
        save_top_k=-1,
        every_n_epochs=save_every,
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        gradient_clip_val=args.grad_clip if args.grad_clip > 0 else None,
        callbacks=[checkpoint_callback],
        log_every_n_steps=5,
    )
    trainer.fit(model, dm)
    log.info("Training done.")


if __name__ == "__main__":
    main()
