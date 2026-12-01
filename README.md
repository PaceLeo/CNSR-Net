# CNSR-Net Inference Package

This package retains only the source code, configuration, frozen CLIP weights, and calibration files required for CNSR-Net inference.

## Directory

- `CNSR-Net/`: CNSR-Net inference source code and its CLIP loading dependencies
- `repro_assets/balanced_phase12/weights/ViT-L-14-336px.pt`: frozen CLIP weights
- `repro_assets/balanced_phase12/balanced_calibration.pt`: Balanced run calibration file

## Dataset Location

If you run subsequent FIgLib data processing or experiment scripts, place the dataset in the package root at:

```text
dataset/FigLib/
```

That is, `dataset/FigLib` at the same level as `CNSR-Net-main`.

## Basic Usage

Run from the `CNSR-Net/` directory, and ensure that the runtime environment has PyTorch, TorchVision, Pillow, PyYAML, NumPy, SciPy, scikit-learn, tqdm, packaging, ftfy, regex, and other dependencies installed:

```python
from wildfire_detection import CNSRNet

detector = CNSRNet(
    config_path="configs/phase12_balanced.yaml",
    calibration_path="../repro_assets/balanced_phase12/balanced_calibration.pt",
    device="cuda",
)
```

After initialization, you need to first call `calibrate_camera` with each camera's normal historical frames, and then call `process_frame` in chronological order.
