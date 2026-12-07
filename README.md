# Pediatric Pneumonia Detection from Chest X-rays

This project classifies pediatric chest X-rays as **NORMAL** or **PNEUMONIA**. It combines an ImageNet-pretrained Xception backbone, a Convolutional Block Attention Module (CBAM), and a custom classification head. The complete data preparation, training, evaluation, and Grad-CAM workflow is in the [notebook](Pneumonia_Diagnosis_Project.ipynb). The [project report](ML_Pneumonia_Detection.pdf) describes the method and experiments in more detail.

> This is a research project evaluated on one dataset. Its results do not establish clinical reliability, and the model should not be used as a standalone diagnostic tool.

## How it works

```mermaid
flowchart LR
    A[Chest X-ray] --> B[Resize to 224 × 224<br/>Xception preprocessing]
    B --> C[Xception backbone<br/>feature extraction]
    C --> D[CBAM<br/>channel and spatial attention]
    D --> E[Global average pooling]
    E --> F[Dense 128 → BN → Dropout 0.4]
    F --> G[Dense 64 → BN → Dropout 0.4]
    G --> H[Sigmoid<br/>PNEUMONIA probability]
```

- **Data:** The Kaggle *Chest X-Ray Images (Pneumonia)* dataset is split into `train`, `val`, and `test`. The notebook maps `NORMAL` to `0` and `PNEUMONIA` to `1`.
- **Preprocessing:** Images are resized to `224 × 224` and passed through `xception.preprocess_input`. Rotation, translation, shear, zoom, and horizontal flips augment the training set only.
- **Model:** Xception (`include_top=False`) extracts feature maps. CBAM applies channel attention followed by spatial attention. The classifier uses two Dense layers with Batch Normalization, Dropout, and L2 regularization before a sigmoid output. Probabilities above `0.5` are classified as `PNEUMONIA`.
- **Training:** Stage 1 freezes Xception and trains the classifier head at a learning rate of `1e-3` for up to 10 epochs. Stage 2 fine-tunes the last 40 backbone layers, except its Batch Normalization layers, at `5e-6` for up to 50 epochs. Both stages use early stopping; stage 2 saves the weights with the lowest validation loss.
- **Loss and evaluation:** Training uses Focal Loss (`γ = 2`, `α = 0.25`) and class weights computed from the training set. The notebook reports accuracy, precision, recall, F1, AUC-ROC, a confusion matrix, and Grad-CAM examples.

## Repository structure

```text
.
├── README.md
├── Pneumonia_Diagnosis_Project.ipynb   # Full workflow and saved run outputs
├── ML_Pneumonia_Detection.pdf          # Method and experiment report
└── docs/
    └── images/                         # Images extracted directly from notebook outputs
        ├── training-history.png
        ├── confusion-matrix-roc.png
        └── gradcam-visualization.png
```

To run the notebook, place the dataset at the following path relative to the repository root:

```text
chest_xray_data/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The dataset and trained weights are not included in this repository. Running the notebook creates `plots/` for figures and `best_model_xception_final_tuned.h5` for the best fine-tuned **weights**.

## Reproduce the experiment

1. Set up Python 3.8. The saved notebook run used TensorFlow 2.10.0. Its other main dependencies are NumPy, pandas, Matplotlib, scikit-learn, Seaborn, and `tf-keras-vis`.

   ```bash
   python3.8 -m venv .venv
   source .venv/bin/activate
   python -m pip install "numpy<1.24" "tensorflow==2.10.0" pandas matplotlib scikit-learn seaborn tf-keras-vis notebook
   ```
2. Download and extract *Chest X-Ray Images (Pneumonia)* from Kaggle into `chest_xray_data/chest_xray/` using the directory structure above. The saved run used 5,216 training images, 16 validation images, and 624 test images.
3. Open the notebook from the repository root and run its cells in order:

   ```bash
   jupyter notebook Pneumonia_Diagnosis_Project.ipynb
   ```

The notebook trains and evaluates the model; there is no separate inference script. Training takes time, and a new run may produce different metrics.

## Results from the saved notebook run

| Metric on 624 test images |  Value |
| ------------------------- | -----: |
| Accuracy                  | 92.15% |
| Precision (PNEUMONIA)     | 94.06% |
| Recall (PNEUMONIA)        | 93.33% |
| F1-score (PNEUMONIA)      | 93.69% |
| AUC-ROC                   | 0.9667 |

The confusion matrix shows 211 correctly classified NORMAL images and 364 correctly classified PNEUMONIA images. There were 23 false positives and 26 false negatives for the PNEUMONIA class.

### Training history

![Training and validation loss and accuracy during fine-tuning](docs/images/training-history.png)

*Loss and accuracy during the fine-tuning stage, extracted from the notebook output.*

### Confusion matrix and ROC curve

![Confusion matrix and ROC curve on the test set](docs/images/confusion-matrix-roc.png)

*Confusion matrix rows are true labels and columns are predicted labels; the ROC curve uses the test set.*

### Grad-CAM examples

![Six chest X-rays with Grad-CAM overlays for the PNEUMONIA class](docs/images/gradcam-visualization.png)

*Examples include correct and incorrect predictions. Warm colors visualize model influence for the PNEUMONIA output; they do not identify clinically confirmed lesions.*
