# RG-LVT

RG-LVT training, evaluation, and occlusion-analysis code for 3D medical image classification.

## Project Layout

- `rg_lvt.py`: RG-LVT model definition.
- `train.py`: training entry point.
- `test.py`: internal train/val/test evaluation entry point.
- `ensemble.py`: logistic-regression ensemble for the three branch probabilities.
- `occlusion.py`: occlusion-analysis entry point.
- `data_loader.py`: train/test dataloader for standard evaluation.
- `occlusion_data_loader.py`: dataloader for case-specific reference sampling used by occlusion analysis.
- `roi_crop.py`: ROI-centered 3D crop transform.
- `losses.py`: training losses and AUC metrics.
- `utils/`: helper functions for early stopping and evaluation plots.

## Setup

```bash
pip install -r requirements.txt
```

## Run

Before running, edit the path values in each entry script for your data, label CSVs, checkpoints, and output folders.

```bash
python train.py
python test.py
python ensemble.py
python occlusion.py
```

Do not commit data folders, checkpoints, TensorBoard logs, or generated result folders.
