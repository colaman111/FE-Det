#!/usr/bin/env python3
"""
FeatureEnhancer: Self-supervised feature enhancement for small object detection.

Key idea: small objects (< 32px) produce weak P3 features. Large objects produce
strong features at all scales. We use the statistical distribution of large-object
features to supervise the enhancement of small-object features.

Module:
  Input:  (B, C, H, W)
  Conv 3×3 expand → CBAM attention → Conv 3×3 compress → Residual
  Output: (B, C, H, W)

Aux loss (Feature Quality Alignment):
  L_fqa = |mean(enhanced_small) - mean(large_ref)|² + |std(enhanced_small) - std(large_ref)|²
  where large_ref is the mean/std of large-object P4 features (known-good quality).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """Lightweight Convolutional Block Attention Module."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        # Channel attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.ch_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        # Spatial attention
        self.sp_conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        # Channel
        ch_att = torch.sigmoid(
            self.ch_mlp(self.avg_pool(x)) + self.ch_mlp(self.max_pool(x))
        )
        x = x * ch_att
        # Spatial
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out = torch.max(x, dim=1, keepdim=True)[0]
        sp_att = torch.sigmoid(self.sp_conv(torch.cat([avg_out, max_out], dim=1)))
        return x * sp_att


class FeatureEnhancer(nn.Module):
    """
    Enhance small-object features via attention + residual.

    Args:
        in_channels: input channels (e.g., 64 for P2)
        hidden_ratio: expansion ratio for hidden channels
    """

    def __init__(self, in_channels, hidden_ratio=2):
        super().__init__()
        hidden = in_channels * hidden_ratio
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )
        self.cbam = CBAM(hidden)
        self.compress = nn.Sequential(
            nn.Conv2d(hidden, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.compress(self.cbam(self.expand(x))))


def feature_quality_loss(enhanced_features, reference_features, small_mask):
    """
    Aux loss: align small-object feature statistics with large-object reference.

    Args:
        enhanced_features: (B, C, H, W) after FeatureEnhancer
        reference_features: (B, C, H/2, W/2) large-object features (P4 or P3)
        small_mask: (B, 1, H, W) boolean — True where small objects are located

    Returns:
        scalar loss
    """
    if not small_mask.any():
        return torch.tensor(0.0, device=enhanced_features.device)

    B, C, H, W = enhanced_features.shape
    # Resize reference to match enhanced spatial dims
    ref_resized = F.interpolate(reference_features, size=(H, W), mode="bilinear", align_corners=False)

    # Extract features in small-object regions
    small_feats = enhanced_features[small_mask.expand(-1, C, -1, -1)].view(C, -1)
    ref_feats = ref_resized[small_mask.expand(-1, C, -1, -1)].view(C, -1)

    if small_feats.shape[1] < 10:
        return torch.tensor(0.0, device=enhanced_features.device)

    # Align mean and std
    loss_mean = ((small_feats.mean(dim=1) - ref_feats.mean(dim=1)) ** 2).mean()
    loss_std = ((small_feats.std(dim=1) - ref_feats.std(dim=1)) ** 2).mean()
    return loss_mean + loss_std


# ═══════════════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    fe = FeatureEnhancer(128, hidden_ratio=2)
    x = torch.randn(2, 128, 160, 160)
    y = fe(x)
    print(f"FeatureEnhancer: {sum(p.numel() for p in fe.parameters())/1e3:.1f}K params")
    print(f"Input: {list(x.shape)} → Output: {list(y.shape)}")

    # Test quality loss
    ref = torch.randn(2, 128, 80, 80)
    mask = torch.zeros(2, 1, 160, 160, dtype=torch.bool)
    mask[:, :, 10:50, 30:70] = True
    loss = feature_quality_loss(y, ref, mask)
    print(f"Quality loss: {loss.item():.4f}")
    print("OK")
