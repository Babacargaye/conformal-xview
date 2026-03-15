# Conformal Prediction on xView Satellite Imagery

This project evaluates the RAPS (Regularized Adaptive Prediction Sets) conformal prediction method on a new domain: satellite image classification using the xView dataset. The objective is to challenge and verify the reproducibility of the RAPS methodology introduced by Angelopoulos et al. (2021) on a dataset with different characteristics than those originally tested (ImageNet, CIFAR).

## Objective

The original RAPS paper demonstrates coverage guarantees on natural image datasets (ImageNet, CIFAR-10, CIFAR-100). This project aims to:

1. Test whether RAPS maintains its theoretical coverage guarantees on satellite imagery
2. Evaluate the behavior of prediction set sizes on a highly imbalanced 3-class problem
3. Analyze per-class coverage to identify potential failure modes
4. Assess the practical utility of conformal prediction for remote sensing applications

## Project Overview

The xView dataset contains high-resolution satellite imagery with 60 object classes. This project:

1. Groups 60 classes into 3 super-classes: Aircrafts, Cars, and Ships
2. Fine-tunes a ResNet50 model pretrained on ImageNet
3. Applies RAPS conformal prediction and verifies coverage guarantees
4. Analyzes prediction set distributions and per-class performance

## Key Results

### Classification Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 88.71% |
| Macro F1-Score | 0.878 |

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Aircrafts | 0.850 | 0.964 | 0.903 | 165 |
| Cars | 0.989 | 0.854 | 0.916 | 1631 |
| Ships | 0.704 | 0.963 | 0.813 | 543 |

### Conformal Prediction Performance (alpha = 0.1)

| Metric | Value |
|--------|-------|
| Guaranteed Coverage | 90% |
| Empirical Coverage | 94.83% |
| Average Set Size | 1.212 |
| Temperature (T) | 0.9487 |
| Threshold (Qhat) | 0.8862 |
| kreg (auto-tuned) | 2 |
| lamda (auto-tuned) | 0.001 |

| Split | Images |
|-------|--------|
| Calibration set | 2338 |
| Test set | 2339 |

### Coverage by Class

| Class | Coverage | Avg Set Size |
|-------|----------|--------------|
| Aircrafts | 97.58% | 1.061 |
| Cars | 92.77% | 1.255 |
| Ships | 98.34% | 1.116 |

### Prediction Set Size Distribution

| Size | Count | Percentage |
|------|-------|------------|
| 1 class | 1870 | 79.9% |
| 2 classes | 449 | 19.2% |
| 3 classes | 20 | 0.9% |

### Example Predictions

| Image | True Class | Prediction Set | Status |
|-------|------------|----------------|--------|
| 1 | Aircrafts | {Aircrafts} | OK |
| 2 | Cars | {Cars, Ships} | OK |
| 6 | Cars | {Ships} | MISS |
| 8 | Cars | {Cars, Ships} | OK |
| 12 | Ships | {Ships, Cars} | OK |
| 14 | Cars | {Aircrafts, Ships} | MISS |

These examples illustrate:
- Most predictions are singletons (Image 1)
- When uncertain, RAPS expands to 2 classes (Images 2, 8, 12)
- Occasional misses occur when the model is confidently wrong (Images 6, 14)

## Findings

### Coverage Guarantee Verification

The RAPS method successfully maintains its theoretical coverage guarantee on satellite imagery:
- **Guaranteed coverage**: 90% (alpha = 0.1)
- **Empirical coverage**: 94.83%
- **Result**: The guarantee holds with a margin of +4.83%

### Observations on Satellite Imagery

1. **Coverage guarantee is satisfied**: Despite the domain shift from natural images to satellite imagery, RAPS provides valid coverage.

2. **Adaptive set sizes**: The method produces informative prediction sets (79.9% singleton sets) while expanding to 2-3 classes for uncertain cases.

3. **Class imbalance handling**: The per-class coverage varies (92.77% to 98.34%), with the dominant class (Cars) showing slightly lower coverage. This suggests potential for class-conditional calibration improvements.

4. **Confusion patterns**: The model frequently hesitates between Cars and Ships, which RAPS compensates for by including both classes in uncertain predictions.

### Comparison with Original Paper

| Aspect | Original Paper (ImageNet) | This Study (xView) |
|--------|---------------------------|-------------------|
| Classes | 1000 | 3 |
| Coverage achieved | ~90% | 94.83% |
| Avg set size | ~2-5 | 1.21 |
| Domain | Natural images | Satellite imagery |

The smaller number of classes leads to more concentrated prediction sets, but the coverage guarantee remains valid.

## Dataset

The xView dataset is a publicly available dataset of satellite imagery from WorldView-3 satellites at 0.3m ground sample distance.

- Source: http://xviewdataset.org/
- Original classes: 60 fine-grained categories
- Grouped into 3 super-classes:
  - **Aircrafts**: Fixed-wing Aircraft, Small Aircraft, Cargo Plane
  - **Cars**: Passenger Vehicle, Small Car
  - **Ships**: Maritime Vessel, Motorboat, Sailboat, Tugboat, Barge, Fishing Vessel, Ferry, Yacht, Container Ship, Oil Tanker

### Dataset Statistics

| Split | Images | Percentage |
|-------|--------|------------|
| Train | 9352 | 60% |
| Validation | 1558 | 10% |
| Calibration | 2338 | 15% |
| Test | 2339 | 15% |

Class distribution in training set:
- Aircrafts: 684 (7.3%)
- Cars: 6429 (68.7%)
- Ships: 2239 (23.9%)

## Project Structure

```
xView data/
├── README.md
├── extract_labels.py      # Extract labels from GeoJSON
├── extract_crops.py       # Extract image crops from bounding boxes
├── finetune_model.py      # Fine-tune ResNet50
├── conformal_prediction.py # Main RAPS evaluation script
├── raps_conformal.py      # RAPS algorithm implementation
├── raps_utils.py          # Utility functions for RAPS
├── train_labels/
│   └── xView_train.geojson
├── train_images/          # Original satellite images (.tif)
├── val_images/            # Validation satellite images (.tif)
├── labels/
│   └── train/             # Extracted labels in YOLO format
├── crops/                 # Extracted image crops (224x224)
│   ├── 0_Aircrafts/
│   ├── 1_Cars/
│   └── 2_Ships/
├── models/
│   └── resnet50_xview_3classes.pth
├── figures/
│   ├── training_curves.png
│   └── confusion_matrix.png
└── outputs/
    ├── split_indices.json
    ├── training_history.csv
    ├── classification_metrics.csv
    ├── conformal_results.csv
    └── *.tex (LaTeX tables)
```

## Requirements

- Python 3.8+
- PyTorch 1.9+
- torchvision
- numpy
- pandas
- Pillow
- tqdm
- scipy
- matplotlib
- scikit-learn

Install dependencies:

```bash
pip install torch torchvision numpy pandas pillow tqdm scipy matplotlib scikit-learn
```

## Reproduction Steps

### 1. Download the xView Dataset

Download the xView dataset from http://xviewdataset.org/ and place:
- Training images in `train_images/`
- Validation images in `val_images/`
- `xView_train.geojson` in `train_labels/`

### 2. Extract Labels

Convert the GeoJSON annotations to YOLO format with 3 super-classes:

```bash
python extract_labels.py
```

This creates label files in `labels/train/` with format:
```
class_id x_center y_center width height
```

### 3. Extract Image Crops

Extract 224x224 crops for each bounding box:

```bash
python extract_crops.py
```

This creates image crops organized by class in `crops/`.

### 4. Fine-tune the Model

Train a ResNet50 model on the extracted crops:

```bash
python finetune_model.py
```

Training parameters:
- Epochs: 10
- Batch size: 32
- Optimizer: Adam (lr=1e-4)
- Loss: CrossEntropyLoss with class weights
- Data augmentation: RandomHorizontalFlip, RandomRotation, ColorJitter

Outputs:
- Model checkpoint: `models/resnet50_xview_3classes.pth`
- Training curves: `figures/training_curves.png`
- Confusion matrix: `figures/confusion_matrix.png`
- Metrics: `outputs/classification_metrics.csv`

### 5. Run Conformal Prediction

Apply RAPS conformal prediction:

```bash
python conformal_prediction.py
```

This script:
1. Loads the trained model
2. Performs Platt scaling (temperature calibration)
3. Calibrates the conformal threshold (Qhat) on the calibration set
4. Evaluates coverage and set sizes on the test set

Outputs:
- Results: `outputs/conformal_results.csv`
- LaTeX table: `outputs/conformal_results.tex`

## Method Details

### RAPS (Regularized Adaptive Prediction Sets)

RAPS is a conformal prediction method that provides prediction sets with guaranteed marginal coverage. Given a classifier and a calibration set, RAPS:

1. **Platt Scaling**: Calibrates the softmax probabilities using temperature scaling
2. **Conformity Score**: Computes scores based on cumulative sorted probabilities with regularization
3. **Threshold Calibration**: Finds threshold Qhat such that (1-alpha) fraction of calibration examples are covered
4. **Prediction Sets**: For new examples, includes classes until cumulative score exceeds Qhat

Key parameters:
- **alpha**: Miscoverage rate (0.1 for 90% coverage guarantee)
- **kreg**: Regularization starts after this many classes
- **lamda**: Regularization strength (penalty for large sets)

### Class Weighting

Due to class imbalance (Cars dominate the dataset), the training loss uses inverse frequency weights:
- Aircrafts: 4.558
- Cars: 0.485
- Ships: 1.392

## Scripts Description

### extract_labels.py

Parses `xView_train.geojson` and:
- Maps 60 original xView classes to 3 super-classes
- Converts polygon coordinates to YOLO bounding box format
- Normalizes coordinates relative to image dimensions

### extract_crops.py

For each label file:
- Opens the corresponding satellite image
- Extracts image crops at bounding box locations
- Filters crops smaller than 16 pixels
- Resizes to 224x224 for model input

### finetune_model.py

- Loads ResNet50 pretrained on ImageNet
- Replaces final layer with Dropout(0.5) + Linear(2048, 3)
- Trains with weighted cross-entropy loss
- Saves best model based on validation accuracy
- Exports training history and evaluation metrics

### raps_conformal.py

Contains the core RAPS implementation:
- `ConformalModel`: Wraps a classifier with conformal prediction
- `platt()`: Temperature scaling calibration
- `gcq()`: Generalized conditional quantile function
- `pick_parameters()`: Automatic tuning of kreg and lamda

### raps_utils.py

Utility functions:
- `validate()`: Evaluate coverage and set sizes
- `get_logits_targets()`: Extract model logits for calibration
- `coverage_size()`: Compute coverage metrics

### conformal_prediction.py

Main evaluation script that:
- Loads the trained model and calibration/test sets
- Creates a ConformalModel with RAPS
- Evaluates and reports coverage metrics
- Analyzes per-class performance
- Exports results to CSV and LaTeX

## References

- Angelopoulos, A. N., Bates, S., Malik, J., & Jordan, M. I. (2021). Uncertainty Sets for Image Classifiers using Conformal Prediction. ICLR 2021. https://github.com/aangelopoulos/conformal_classification
- xView Dataset: Lam, D., et al. (2018). xView: Objects in Context in Overhead Imagery. arXiv:1802.07856.

## Reproducibility Note

This project was developed as part of a methodology course to evaluate the reproducibility of machine learning methods. The RAPS implementation was adapted from the original authors' code to support arbitrary class numbers (the original code assumes 1000 classes for ImageNet).

## License

This project uses the xView dataset which is available under its own license terms. Please refer to http://xviewdataset.org/ for dataset licensing.

## Author

ENSAI 3A - Methodologie Project
