# CM4126 — Knee Osteoarthritis (KOA) Kellgren–Lawrence Grading

Reproducible PyTorch computer vision coursework project for automated Kellgren–Lawrence (KL) severity grading (Grades 0–4) of plain knee radiographs from the Osteoarthritis Initiative (OAI) benchmark.

> **Disclaimer:** This pipeline is a research and methods study on a public benchmark only. It has not been validated for clinical diagnosis.

## Project Structure

```text
cm4126-koa-grading/
├── KOA_Grading_CM4126.ipynb   # Main deliverable Jupyter Notebook (Sections 1–6)
├── app.py                     # Interactive Streamlit inference & Grad-CAM prototype
├── src/                       # Reusable Python modules
│   ├── __init__.py
│   ├── data_utils.py          # Dataset path discovery, EDA summaries, MD5/pHash leakage audit
│   ├── datasets.py            # KOADataset, baseline/preprocessed transforms, DataLoaders
│   ├── metrics.py             # Accuracy, MAE, QWK, per-class metrics, master table builder
│   ├── models.py              # BaselineCNN, ResNet-50, EfficientNet-B0, differential optimizer
│   ├── preprocessing.py       # Anatomical joint-region cropping & CLAHE luminance enhancement
│   ├── train_eval.py          # Reproducibility, class-weighted ordinal loss, training, multi-seed
│   └── visualisation.py       # Publication figures, learning curves, confusion matrices, Grad-CAM
├── checkpoints/               # Saved model weights (.pth, git-ignored)
├── data/                      # Local dataset directory (git-ignored)
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

## Setup Instructions

1. **Create and activate a virtual environment** (Python 3.10+ recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Dataset Placement

Download the **Knee Osteoarthritis Dataset with Severity Grading** (Chen et al., 2019 / OAI benchmark) from Kaggle and extract it inside `data/` so that `train/`, `val/`, and `test/` contain class folders `0/` through `4/`:

```text
data/
├── train/
│   ├── 0/
│   ├── 1/
│   ├── 2/
│   ├── 3/
│   └── 4/
├── val/
│   └── 0/ ... 4/
└── test/
    └── 0/ ... 4/
```

The dataset loader in `src/data_utils.py` (`discover_dataset_root`) automatically detects the root folder inside `data/` whether the split directories sit directly under `data/` or inside a nested extracted archive subfolder.

## Running the Notebook (`KOA_Grading_CM4126.ipynb`)

Launch Jupyter Lab or Jupyter Notebook from the repository root (or open in VS Code / Google Colab with a GPU runtime):

```bash
jupyter lab KOA_Grading_CM4126.ipynb
# or
jupyter notebook KOA_Grading_CM4126.ipynb
```

Run cells sequentially from top to bottom. Training checkpoints (`baseline_seed42.pth`, `improved_best_seed42.pth`, etc.) are saved automatically into `checkpoints/` based on highest validation Quadratic Weighted Kappa (QWK), and all experiments use fixed seeds (`42`, `123`, `2026`).

## Launching the Interactive Streamlit Prototype (`app.py`)

Once a trained checkpoint (e.g. `checkpoints/improved_best_seed42.pth` or `checkpoints/baseline_seed42.pth`) is saved in `checkpoints/`, start the interactive inference and Grad-CAM demo from the repository root:

```bash
streamlit run app.py
```

The prototype automatically detects available `.pth` checkpoints in `checkpoints/`, applies anatomical joint-region cropping and CLAHE preprocessing (`KOAPreprocessingTransform`), displays predicted KL Grade 0–4 probabilities, and renders live `GradCAM` saliency overlays.
