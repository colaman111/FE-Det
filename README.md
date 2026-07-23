# FE-Det: Feature Quality Enhancement for Small Object Detection in Safety Helmet Monitoring

Official implementation of "Beyond Resolution: Feature Quality Enhancement for Small Object Detection in Safety Helmet Monitoring" (MTAP, 2026).

## Overview

FE-Det extends YOLOv8n with a P2 detection head (stride=4) and a lightweight FeatureEnhancer module (38K parameters) that applies channel-spatial attention (CBAM) with residual refinement on the P2 pathway. On the SHWD benchmark, FE-Det achieves **95.2% mAP@0.5** and **62.5% mAP@0.5:0.95** with only 2.82M parameters.

## Key Features

- **P2 detection head** (stride=4, 160×160) for small objects
- **FeatureEnhancer module** with CBAM attention + residual connection (~38K params)
- **Lightweight**: 2.82M params (6.3% fewer than YOLOv8n baseline)
- **State-of-the-art**: 95.2% mAP@0.5 on SHWD

## Installation

```bash
pip install ultralytics==8.4.100 torch==2.6.0
```

## Quick Start

```python
from ultralytics import YOLO

# Load pretrained FE-Det model
model = YOLO('weights/fe_det_shwd.pt')

# Run inference
results = model.predict('construction_site.jpg', imgsz=640, conf=0.25)
results[0].show()
```

## Training

```bash
python train_ablation.py --variant p2-fe --epochs 300 --batch 16 --device 0
```

## Model Weights

| Model | mAP@0.5 | mAP@0.5:0.95 | Params | Download |
|-------|---------|---------------|--------|----------|
| FE-Det | 95.20% | 62.52% | 2.82M | [fe_det_shwd.pt](weights/fe_det_shwd.pt) |
| YOLOv8n (baseline) | 94.24% | 61.00% | 3.01M | [baseline_shwd.pt](weights/baseline_shwd.pt) |

## Citation

```bibtex
@article{huang2026fedet,
  title={Beyond Resolution: Feature Quality Enhancement for Small Object Detection in Safety Helmet Monitoring},
  author={Huang, Pinchao and Cai, Xingying},
  journal={Multimedia Tools and Applications},
  year={2026},
  publisher={Springer}
}
```

## License

This project is released under the MIT License.
