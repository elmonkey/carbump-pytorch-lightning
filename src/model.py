"""
Collision detection network (device-agnostic, PyTorch-native).
Compatible with whole_network_4 checkpoints.
"""
from copy import copy
import torch
import torch.nn as nn


class LinearProj(nn.Module):
    def __init__(self, input_size, output_size, dropout_prob=None, activation=nn.LeakyReLU):
        super().__init__()
        input_size = int(input_size)
        output_size = int(output_size)
        self.output_size = copy(output_size)
        if dropout_prob is not None:
            dropout_prob = float(dropout_prob)
        if activation is None:
            self.forproj = nn.Sequential(
                nn.Dropout(p=dropout_prob, inplace=False) if dropout_prob is not None else nn.Identity(),
                nn.Linear(input_size, output_size),
            )
        else:
            layers = [nn.Linear(input_size, output_size), activation()]
            if dropout_prob is not None:
                layers.insert(0, nn.Dropout(p=dropout_prob, inplace=False))
            self.forproj = nn.Sequential(*layers)

    def forward(self, xx, ww=None):
        assert ww is None, str(ww)
        return self.forproj(xx)


class CollisionNet(nn.Module):
    """
    Temporal + spatial relational network for binary collision detection.
    Input: (batch, seqlen, objs, feat) per sample (variable objs in list batch).
    """
    # Temporal frame offsets: 5 combinations of 4 frames
    TEMPORAL_INDEX = [
        [-9, -6, -3, 0],
        [-6, -3, 0, 3],
        [-3, 0, 3, 6],
        [0, 3, 6, 9],
        [-9, -3, 3, 9],
    ]
    nframe_concatenate = 4
    n_combination = 5

    def __init__(self, observation_size, num_event_classes, dropout_prob=None, use_bayes_proj=None):
        super().__init__()
        self.observation_size = int(observation_size)
        self.num_event_classes = int(num_event_classes)
        self.feat_size = self.observation_size

        self.rnn_embed = nn.GRU(
            input_size=int(self.feat_size),
            hidden_size=32,
            num_layers=1,
            batch_first=False,
            bidirectional=True,
        )

        self.pair_embed_func1_1st = LinearProj(self.feat_size, 32)
        self.pairbnorm1_1st = nn.BatchNorm1d(32)
        self.pair_embed_func2_1st = LinearProj(32, 64)
        self.pairbnorm2_1st = nn.BatchNorm1d(64)

        ptemp_1_in_1st = self.feat_size * self.nframe_concatenate
        ptemp_1_out_1st = max(128, ptemp_1_in_1st)
        self.ptemp_1_func_1st = LinearProj(ptemp_1_in_1st, ptemp_1_out_1st)
        self.ptemp_bnorm1_1st = nn.BatchNorm1d(ptemp_1_out_1st)
        self.ptemp_2_func_1st = LinearProj(ptemp_1_out_1st, 128)
        self.ptemp_bnorm2_1st = nn.BatchNorm1d(128)
        self.ptemp_3_func_1st = LinearProj(128, 128)
        self.ptemp_bnorm3_1st = nn.BatchNorm1d(128)

        self.ptemp_1_func_2nd = LinearProj(128, 128)
        self.ptemp_bnorm1_2nd = nn.BatchNorm1d(128)
        self.ptemp_2_func_2nd = LinearProj(128, 128)
        self.ptemp_bnorm2_2nd = nn.BatchNorm1d(128)

        pspat_1_in_1st = (128 + 64 + 64) * 2
        self.pspat_1_1st = LinearProj(pspat_1_in_1st, pspat_1_in_1st)
        self.pspat_bnorm1_1st = nn.BatchNorm1d(pspat_1_in_1st)
        self.pspat_2_1st = LinearProj(pspat_1_in_1st, 256)
        self.pspat_bnorm2_1st = nn.BatchNorm1d(256)

        self.pspat_1_2nd = LinearProj(256, 256)
        self.pspat_bnorm1_2nd = nn.BatchNorm1d(256)
        self.pspat_2_2nd = LinearProj(256, 256)
        self.pspat_bnorm2_2nd = nn.BatchNorm1d(256)

        self.pspat_1_3rd = LinearProj(256 * 2, 128)
        self.pspat_bnorm1_3rd = nn.BatchNorm1d(128)
        self.pspat_2_3rd = LinearProj(128, 2)
        self.pspat_bnorm2_3rd = nn.BatchNorm1d(2)

        self.topsoftmax = nn.Softmax(dim=5)

        # Register temporal index as buffer (moves with device)
        idx = torch.tensor(self.TEMPORAL_INDEX, dtype=torch.long)  # (5, 4)
        self.register_buffer("_temporal_index", idx)

    def _build_temporal_features(self, xx, isize):
        """Vectorized temporal feature construction. xx: (seq, batch, objs, feat)."""
        seq, batch, objs, feat = isize
        device = xx.device
        idx = self._temporal_index  # (5, 4)
        # Frame indices for each (t, combination, slot): t + offset, clamped
        t = torch.arange(seq, device=device).view(seq, 1, 1, 1, 1)  # (seq,1,1,1,1)
        off = idx.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1,1,1,5,4)
        frame_idx = (t + off).clamp(0, seq - 1)  # (seq,1,1,5,4)
        frame_idx = frame_idx.expand(seq, batch, objs, 5, 4)
        batch_idx = torch.arange(batch, device=device).view(1, batch, 1, 1, 1).expand_as(frame_idx)
        obj_idx = torch.arange(objs, device=device).view(1, 1, objs, 1, 1).expand_as(frame_idx)
        # Gather: xx[frame_idx, batch_idx, obj_idx, :] -> (seq, batch, objs, 5, 4, feat)
        selected = xx[frame_idx, batch_idx, obj_idx, :]
        xx_temporal = selected.reshape(seq, batch, objs, 5, 4 * feat)
        return xx_temporal

    def forward(self, xx, ww=None):
        assert ww is None, str(ww)
        xx = xx.transpose(0, 1).contiguous()
        isize = tuple(xx.size())
        size_seq, size_batch, size_objs = isize[:3]

        xrnn, _ = self.rnn_embed(
            xx.contiguous().view(size_seq, size_batch * size_objs, isize[3])
        )
        xrnn = xrnn.contiguous().view(size_seq, size_batch, size_objs, -1)

        xx_temporal = self._build_temporal_features(xx, isize)
        temporal_size = xx_temporal.size()

        xx_temporal = xx_temporal.reshape(-1, temporal_size[-1])
        xx_temporal = self.ptemp_1_func_1st(xx_temporal)
        xx_temporal = self.ptemp_bnorm1_1st(xx_temporal)
        xx_temporal = self.ptemp_2_func_1st(xx_temporal)
        xx_temporal = self.ptemp_bnorm2_1st(xx_temporal)
        xx_temporal = self.ptemp_3_func_1st(xx_temporal)
        xx_temporal = self.ptemp_bnorm3_1st(xx_temporal)
        xx_temporal = xx_temporal.view(
            temporal_size[0], temporal_size[1], temporal_size[2], temporal_size[3], -1
        ).sum(3)
        xx_temporal = xx_temporal.reshape(-1, xx_temporal.size(-1))
        xx_temporal = self.ptemp_1_func_2nd(xx_temporal)
        xx_temporal = self.ptemp_bnorm1_2nd(xx_temporal)
        xx_temporal = self.ptemp_2_func_2nd(xx_temporal)
        xx_temporal = self.ptemp_bnorm2_2nd(xx_temporal)
        xx_temporal = xx_temporal.view(
            temporal_size[0], temporal_size[1], temporal_size[2], -1
        )

        xx_flat = xx.reshape(-1, isize[-1])
        xx_flat = self.pair_embed_func1_1st(xx_flat)
        xx_flat = self.pairbnorm1_1st(xx_flat)
        xx_flat = self.pair_embed_func2_1st(xx_flat)
        xx_flat = self.pairbnorm2_1st(xx_flat)
        xx = xx_flat.view(isize[0], isize[1], isize[2], -1)

        xx = torch.cat((xx, xrnn, xx_temporal), dim=3)
        isize = tuple(xx.size())

        first_one = xx.unsqueeze(2).expand(*isize[:3], isize[2], isize[3])
        second_one = xx.unsqueeze(3).expand(*isize[:3], isize[2], isize[3])
        xx = torch.cat((first_one, second_one), dim=4).reshape(-1, xx.size(-1))
        xx = self.pspat_1_1st(xx)
        xx = self.pspat_bnorm1_1st(xx)
        xx = self.pspat_2_1st(xx)
        xx = self.pspat_bnorm2_1st(xx)
        xx = xx.view(isize[0], isize[1], isize[2], isize[2], -1).sum(3)
        xx = xx.reshape(-1, xx.size(-1))
        xx = self.pspat_1_2nd(xx)
        xx = self.pspat_bnorm1_2nd(xx)
        xx = self.pspat_2_2nd(xx)
        xx = self.pspat_bnorm2_2nd(xx)
        xx = xx.view(isize[0], isize[1], isize[2], -1)
        isize = tuple(xx.size())
        first_one = xx.unsqueeze(2).expand(*isize[:3], isize[2], isize[3])
        second_one = xx.unsqueeze(3).expand(*isize[:3], isize[2], isize[3])
        xx = torch.cat((first_one, second_one), dim=4).reshape(-1, xx.size(-1))
        xx = self.pspat_1_3rd(xx)
        xx = self.pspat_bnorm1_3rd(xx)
        xx = self.pspat_2_3rd(xx)
        xx = self.pspat_bnorm2_3rd(xx)
        xx = xx.view(isize[0], isize[1], isize[2], isize[2], -1)
        isize = tuple(xx.size())
        xclas = xx.view(isize[0], isize[1], isize[2], isize[3], isize[4] // 2, 2)
        xclas = self.topsoftmax(xclas.transpose(0, 1))
        return xclas

    def get_saveable_model(self):
        return self
