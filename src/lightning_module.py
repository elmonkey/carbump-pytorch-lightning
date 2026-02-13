"""
PyTorch Lightning module for collision detection: training/val steps and metrics.
"""
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from sklearn.metrics import roc_auc_score, average_precision_score

from src.model import CollisionNet
from helpers import get_relaxed_x_to_y


def _is_dynamic_batch(batch):
    """Batch is list of (x, y, mask, meta) when pad_obj_tensors_to_maxobjs=False."""
    if not isinstance(batch, list) or len(batch) < 1:
        return False
    first = batch[0]
    return (
        isinstance(first, (tuple, list))
        and len(first) >= 2
        and isinstance(first[0], torch.Tensor)
        and isinstance(first[1], torch.Tensor)
    )


def _loss_and_metrics(model, batch, use_weights=True):
    """
    Compute weighted CE loss and optional mAP, AUC, accuracy.
    batch: list of (x, y, mask, meta); each x (1, seq, objs, feat), y (1, seq, objs, objs, 1).
    """
    x_list = [b[0] for b in batch]
    y_list = [b[1] for b in batch]
    device = next(model.parameters()).device
    total_loss = 0.0
    aps, aucs, accs = [], [], []
    criterion = nn.CrossEntropyLoss(reduction="mean")

    for xin, you in zip(x_list, y_list):
        xin = xin.to(device, non_blocking=True)
        you = you.to(device, non_blocking=True)
        out_clas = model(xin)
        output = out_clas.reshape(-1, out_clas.shape[-1])
        label = you.reshape(-1).long()

        if use_weights and label.numel() > 0:
            pos = label.sum().float().clamp(min=1e-6)
            total = label.numel()
            w_neg = (pos / total).clamp(0.0, 1.0)
            weight = torch.stack([w_neg, 1.0 - w_neg])
            total_loss = total_loss + nn.functional.cross_entropy(
                output, label, weight=weight, reduction="mean"
            )
        else:
            total_loss = total_loss + criterion(output, label)

        yp = out_clas.detach().cpu().numpy()
        ytru = you.cpu().numpy()
        if np.any(ytru == 1):
            yp = yp[:, :, :, :, :, 1]
            yp = get_relaxed_x_to_y(yp, ytru, relaxed_win=3)
            c4roc_yp = yp.flatten()
            c4roc_yT = ytru.flatten()
            aps.append(average_precision_score(c4roc_yT, c4roc_yp))
            aucs.append(roc_auc_score(c4roc_yT, c4roc_yp))
            yp_bin = (yp >= 0.5).astype(np.float64)
            accs.append(float(np.mean(ytru == yp_bin)))

    n = max(1, len(x_list))
    loss = total_loss / n
    mAP = float(np.mean(aps)) if aps else 0.0
    mAUC = float(np.mean(aucs)) if aucs else 0.0
    mAcc = float(np.mean(accs)) if accs else 0.0
    return loss, mAP, mAUC, mAcc


class CarbumpLightningModule(pl.LightningModule):
    def __init__(
        self,
        observation_size: int,
        num_event_classes: int,
        lr: float = 0.01 / 128.0,
        drop_lr_after: int = 5000,
        drop_lr_scale: float = 1.0 / 6.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = CollisionNet(
            observation_size=observation_size,
            num_event_classes=num_event_classes,
        )
        self.lr = lr
        self.drop_lr_after = drop_lr_after
        self.drop_lr_scale = drop_lr_scale

    def forward(self, x, w=None):
        return self.model(x, ww=w)

    def training_step(self, batch, batch_idx):
        if not _is_dynamic_batch(batch):
            raise ValueError("Expected dynamic batch (list of (x,y,mask,meta))")
        loss, mAP, mAUC, mAcc = _loss_and_metrics(self.model, batch, use_weights=True)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_mAP", mAP, on_step=False, on_epoch=True)
        self.log("train_AUC", mAUC, on_step=False, on_epoch=True)
        self.log("train_acc", mAcc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if not _is_dynamic_batch(batch):
            raise ValueError("Expected dynamic batch")
        loss, mAP, mAUC, mAcc = _loss_and_metrics(self.model, batch, use_weights=True)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_mAP", mAP, on_step=False, on_epoch=True)
        self.log("val_AUC", mAUC, on_step=False, on_epoch=True)
        self.log("val_acc", mAcc, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.lr,
            betas=(0.8, 0.95),
            eps=1e-4,
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.MultiStepLR(
                    opt,
                    milestones=[self.drop_lr_after],
                    gamma=self.drop_lr_scale,
                ),
                "interval": "step",
                "frequency": 1,
            },
        }
