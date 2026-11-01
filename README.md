# Lung CT Segmentation & Visualization (MVP)

A reproducible demo pipeline for 3D lung-region segmentation from CT volumes using PyTorch, MONAI-compatible transforms, SimpleITK I/O, and a Streamlit three-plane viewer.


## Scope and honesty
This repository is a portfolio starter implementation. It does **not** include LUNA16 scans or trained weights. Metrics such as Dice are not claimed: train/evaluate on the dataset and populate `reports/` with measured results before presenting performance numbers.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Put NIfTI volumes (`.nii` or `.nii.gz`) under `data/images/`. Masks, when available, go in `data/masks/` with matching filenames. This starter provides preprocessing, a small 3D U-Net, training, inference, Dice calculation, and a viewer. For LUNA16, first obtain the dataset through its official access instructions and prepare labels for your chosen lung-region task; nodule annotations are not lung masks.


## Train / infer / view
```bash
python scripts/train.py --images data/images --masks data/masks --epochs 10 --out checkpoints/model.pt
python scripts/infer.py --image data/images/example.nii.gz --weights checkpoints/model.pt --out outputs/example_mask.nii.gz
streamlit run app.py
```

Viewer: select a CT and optional segmentation, then navigate axial/coronal/sagittal views with sliders. This is for research/education, not clinical use.

## Structure
- `src/segmentation.py`: model, loss, metrics
- `src/io_utils.py`: SimpleITK image utilities
- `scripts/train.py`, `scripts/infer.py`: CLI pipeline
- `app.py`: Streamlit viewer
