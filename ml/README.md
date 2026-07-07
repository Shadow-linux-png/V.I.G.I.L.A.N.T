# VIGILANT ML Training Module

This module contains machine learning training scripts for the VIGILANT intrusion detection system.

## Structure

```
ml/
├── models/           # Saved model weights (.pth files)
├── datasets/         # Processed datasets
├── outputs/          # Evaluation metrics and plots
├── train_model.py    # Main training script
├── requirements.txt  # Python dependencies
└── README.md        # This file
```

## Installation

Install the required dependencies:

```bash
pip install -r ml/requirements.txt
```

## Usage

Run the training script from the project root:

```bash
python ml/train_model.py
```

This will:
1. Load the COCO dataset from `annotations/instances_val2017.json` and `val2017/` images
2. Train two ResNet18 models:
   - One for 25 epochs
   - One for 35 epochs
3. Save trained models to `ml/models/`
4. Generate comprehensive evaluation metrics
5. Save plots and metrics to `ml/outputs/`

## Evaluation Metrics

The script outputs the following metrics for each model:

### 1. F1 Score
- **Macro F1**: Average F1 score across all classes (treats all classes equally)
- **Micro F1**: Global F1 score calculated by counting total true positives, false negatives, and false positives

### 2. Recall Value
- **Macro Recall**: Average recall across all classes
- **Micro Recall**: Global recall score

### 3. AUC (Area Under the ROC Curve)
- **Macro AUC**: Average AUC across all classes
- **Micro AUC**: Global AUC score
- **Explanation**: AUC measures the entire two-dimensional area underneath the ROC curve. It provides an aggregate measure of performance across all possible classification thresholds. AUC ranges from 0 to 1, where 1 represents a perfect model and 0.5 represents a random classifier.

### 4. ROC (Receiver Operating Characteristic)
- **Explanation**: ROC is a probability curve that plots the True Positive Rate (TPR) against the False Positive Rate (FPR) at various threshold settings. It shows the trade-off between sensitivity (TPR) and specificity (1-FPR). The closer the curve follows the left-hand border and then the top border of the ROC space, the more accurate the test.
- The script generates ROC curve plots saved as `vigilant_model_Xepochs_roc_curve.png`

### 5. Confusion Matrix
- **Explanation**: Confusion Matrix shows the performance of a classification model. It displays the number of correct and incorrect predictions broken down by each class. The diagonal elements represent correct predictions, while off-diagonal elements represent misclassifications.
- The script generates confusion matrix plots saved as `vigilant_model_Xepochs_confusion_matrix.png`

### 6. Accuracy
- **Test Accuracy**: Overall accuracy on the validation set
- **Validation Accuracy**: Same as test accuracy (uses validation split)

## Output Files

After training, you will find:

- `ml/models/vigilant_model_25epochs.pth` - Model trained for 25 epochs
- `ml/models/vigilant_model_35epochs.pth` - Model trained for 35 epochs
- `ml/outputs/vigilant_model_25epochs_metrics.json` - Metrics for 25-epoch model
- `ml/outputs/vigilant_model_35epochs_metrics.json` - Metrics for 35-epoch model
- `ml/outputs/vigilant_model_25epochs_roc_curve.png` - ROC curve plot
- `ml/outputs/vigilant_model_35epochs_roc_curve.png` - ROC curve plot
- `ml/outputs/vigilant_model_25epochs_confusion_matrix.png` - Confusion matrix plot
- `ml/outputs/vigilant_model_35epochs_confusion_matrix.png` - Confusion matrix plot

## Dataset

The training uses:
- **Annotations**: `annotations/instances_val2017.json` (COCO format annotations)
- **Images**: `val2017/` (COCO validation images)

The dataset is automatically split into 80% training and 20% validation.

## Model Architecture

The script uses a pre-trained ResNet18 model with a modified final layer to match the number of classes in the COCO dataset.

## Hardware Requirements

- GPU recommended (CUDA) for faster training
- Minimum 8GB RAM
- ~5GB disk space for dataset and models
