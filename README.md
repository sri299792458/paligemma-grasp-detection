# Fine-Tuning PaliGemma for Grasp Detection

This project fine-tunes PaliGemma for robotic grasp detection on the Cornell Grasp Dataset.

The main workflow lives in `homework1.ipynb`, with supporting utilities in `utils.py` and qualitative outputs under `images/`.

## Requirements

- Python 3.10 or newer
- CUDA 12.x recommended for training

## Installation

```bash
pip install torch transformers supervision numpy Pillow tqdm gdown
```

## Usage

Work through `homework1.ipynb` in order. The notebook covers:

- downloading the dataset and model assets
- preparing grasp examples
- fine-tuning PaliGemma
- evaluating predictions
- visualizing qualitative grasp outputs

## Repository Notes

- `Homework1-sri.md` contains the written report
- `images/` stores qualitative examples from the project
- `utils.py` includes the Google Drive download helper used by the notebook
