#!/usr/bin/env python3
"""Build YOLOv8n-P2-FE model programmatically (avoid YAML parsing issues)."""
import torch
import torch.nn as nn
from ultralytics.nn.modules import Conv, C2f, SPPF, Concat, Detect
from models.feature_enhancer import FeatureEnhancer


def build_yolov8n_p2_fe(nc=2):
    """
    Build YOLOv8n-P2-FE: standard YOLOv8n backbone + PAFPN extended to P2.

    Returns: nn.Sequential of layers
    """
    # Width/depth multipliers for YOLOv8n
    w = 0.25  # width multiplier for nano
    d = 0.33  # depth multiplier for nano

    def c2f_depth(n):
        return max(1, round(n * d))

    def ch(c):
        return max(16, round(c * w) // 4 * 4)

    # ── Backbone ──
    # [0] P1/2
    # [1] P2/4
    # [2]
    # [3] P3/8
    # [4]
    # [5] P4/16
    # [6]
    # [7] P5/32
    # [8]
    # [9] SPPF

    layers = nn.ModuleList()
    ch_list = [3]  # input channels

    # 0: P1/2
    layers.append(Conv(3, ch(64), 3, 2))
    ch_list.append(ch(64))

    # 1: P2/4
    layers.append(Conv(ch(64), ch(128), 3, 2))
    ch_list.append(ch(128))

    # 2
    layers.append(C2f(ch(128), ch(128), c2f_depth(3), True))
    ch_list.append(ch(128))

    # 3: P3/8
    layers.append(Conv(ch(128), ch(256), 3, 2))
    ch_list.append(ch(256))

    # 4
    layers.append(C2f(ch(256), ch(256), c2f_depth(6), True))
    ch_list.append(ch(256))

    # 5: P4/16
    layers.append(Conv(ch(256), ch(512), 3, 2))
    ch_list.append(ch(512))

    # 6
    layers.append(C2f(ch(512), ch(512), c2f_depth(6), True))
    ch_list.append(ch(512))

    # 7: P5/32
    layers.append(Conv(ch(512), ch(1024), 3, 2))
    ch_list.append(ch(1024))

    # 8
    layers.append(C2f(ch(1024), ch(1024), c2f_depth(3), True))
    ch_list.append(ch(1024))

    # 9: SPPF
    layers.append(SPPF(ch(1024), ch(1024), 5))
    ch_list.append(ch(1024))

    # ── Neck (PAFPN + P2) ──
    # 10: Upsample P5 → P4
    layers.append(nn.Upsample(None, 2, "nearest"))
    ch_list.append(ch(1024))

    # 11: Concat [10, 6]
    layers.append(Concat(1))
    ch_list.append(ch(1024) + ch(512))

    # 12: C2f
    layers.append(C2f(ch(1024)+ch(512), ch(512), c2f_depth(3)))
    ch_list.append(ch(512))

    # 13: Upsample P4 → P3
    layers.append(nn.Upsample(None, 2, "nearest"))
    ch_list.append(ch(512))

    # 14: Concat [13, 4]
    layers.append(Concat(1))
    ch_list.append(ch(512) + ch(256))

    # 15: C2f (P3 neck output)
    layers.append(C2f(ch(512)+ch(256), ch(256), c2f_depth(3)))
    ch_list.append(ch(256))

    # 16: Upsample P3 → P2
    layers.append(nn.Upsample(None, 2, "nearest"))
    ch_list.append(ch(256))

    # 17: Concat [16, 2]
    layers.append(Concat(1))
    ch_list.append(ch(256) + ch(128))

    # 18: C2f (P2 neck output)
    layers.append(C2f(ch(256)+ch(128), ch(128), c2f_depth(3)))
    ch_list.append(ch(128))

    # 19: FeatureEnhancer (P2 → P2')
    layers.append(FeatureEnhancer(ch(128), hidden_ratio=2))
    ch_list.append(ch(128))

    # 20: Conv P2' back down
    layers.append(Conv(ch(128), ch(128), 3, 2))
    ch_list.append(ch(128))

    # 21: Concat [20, 15]
    layers.append(Concat(1))
    ch_list.append(ch(128) + ch(256))

    # 22: C2f (P3 enhanced)
    layers.append(C2f(ch(128)+ch(256), ch(256), c2f_depth(3)))
    ch_list.append(ch(256))

    # 23: Conv P3 → P4
    layers.append(Conv(ch(256), ch(256), 3, 2))
    ch_list.append(ch(256))

    # 24: Concat [23, 12]
    layers.append(Concat(1))
    ch_list.append(ch(256) + ch(512))

    # 25: C2f (P4 enhanced)
    layers.append(C2f(ch(256)+ch(512), ch(512), c2f_depth(3)))
    ch_list.append(ch(512))

    # 26: Conv P4 → P5
    layers.append(Conv(ch(512), ch(512), 3, 2))
    ch_list.append(ch(512))

    # 27: Concat [26, 9]
    layers.append(Concat(1))
    ch_list.append(ch(512) + ch(1024))

    # 28: C2f (P5 enhanced)
    layers.append(C2f(ch(512)+ch(1024), ch(1024), c2f_depth(3)))
    ch_list.append(ch(1024))

    # 29: Detect head [P2'(19), P3(22), P4(25), P5(28)]
    detect = Detect(nc=nc, ch=(ch(128), ch(256), ch(512), ch(1024)))
    detect.stride = torch.tensor([4, 8, 16, 32])
    layers.append(detect)

    # ── Set 'f' (from) attribute on ALL layers for DetectionModel compatibility ──
    f_vals = [
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,    # 0-9: backbone
        -1, [-1, 6], -1, -1, [-1, 4], -1,            # 10-15: neck top-down
        -1, [-1, 2], -1, -1,                          # 16-19: P2 + FE
        -1, [-1, 15], -1,                             # 20-22: bottom-up P3
        -1, [-1, 12], -1,                             # 23-25: bottom-up P4
        -1, [-1, 9], -1,                              # 26-28: bottom-up P5
        [19, 22, 25, 28],                             # 29: detect
    ]
    for i, f_val in enumerate(f_vals):
        layers[i].f = f_val
        layers[i].i = i

    return layers, ch_list


if __name__ == "__main__":
    layers, ch_list = build_yolov8n_p2_fe(nc=2)
    n_params = sum(p.numel() for p in layers.parameters())
    print(f"YOLOv8n-P2-FE: {n_params/1e6:.3f}M params, {len(layers)} layers")
    for i, layer in enumerate(layers):
        name = type(layer).__name__
        print(f"  [{i:2d}] {name:<20s}  ch in={ch_list[i]:>4d}  out={ch_list[i+1]:>4d}")
