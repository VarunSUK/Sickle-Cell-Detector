# Sickle Cell Disease Detection Using Deep Learning

## 🧬 Project Overview
This project applies deep learning to automate the detection of Sickle Cell Disease (SCD) from microscopic blood smear images, aiming to improve diagnostic accessibility in low-resource settings.

## 🎯 Project Goals
- Develop a deep learning model to classify red blood cells as healthy or sickled
- Achieve high accuracy in detection while maintaining interpretability
- Create a solution that can be deployed in resource-constrained environments

## 🗂️ Project Structure
```
sickle_cell_detection/
├── config/               # Configuration files
├── data/                 # Dataset (not versioned)
│   ├── raw/             # Original data
│   └── processed/       # Processed data
├── notebooks/           # Jupyter notebooks for EDA and prototyping
├── reports/             # Generated analysis and figures
│   └── figures/
├── src/                 # Source code
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Model architectures
│   └── utils/          # Utility functions
└── requirements.txt    # Python dependencies
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation
1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Dataset
The dataset consists of microscopic blood smear images from Uganda, available on Kaggle. It contains:
- Positive (sickled) cells: 844 images (422 photos, each with and without annotation boxes)
- Negative (healthy) cells: 147 images

## 🤖 Model Development
- Transfer learning with a pre-trained ResNet50
- Photos cropped to the centre of the slide, in four rotations
- Class weighting for the imbalance between positive and negative photos
- Settings chosen by cross-validation, with a separate held-out test set
- Grad-CAM heatmaps to show which areas drive a prediction

## 📈 Results
The model is a ResNet50 (pre-trained on ImageNet) with a logistic classifier. It uses photos **without** annotation boxes, cropped to the centre of the slide. It was tested on 108 held-out photos (79 positive, 29 negative), with near-duplicates of training photos kept out of the test set. Full numbers are in [`reports/model_metrics.json`](reports/model_metrics.json).

| Metric | Value | 95% interval |
|---|---|---|
| Accuracy | 94.4% | 88.4% to 97.4% |
| Sensitivity (recall) | 93.7% | 86.0% to 97.3% |
| Specificity | 96.6% | 82.8% to 99.4% |
| Precision | 98.7% | 92.8% to 99.8% |
| F1 score | 0.961 | 0.927 to 0.987 |
| ROC AUC | 0.993 | 0.981 to 1.000 |

Five-fold cross-validation on the 461 training photos gives a ROC AUC of 0.984 and a balanced accuracy of 93.9%.

### Why this replaced the earlier 98.8% result
The first model was trained on positive photos with boxes drawn around the sickled cells, and it learned to spot the boxes. It flagged 98.6% of positives with boxes but only 29.9% without. The new model finds 93.7% of positives without boxes. The older `*training_history.json` and `*training_log.csv` files in `reports/` belong to the earlier models.

### ⚠️ Limits
- **The photos give away more than cell shape.** Even with the cells blurred into blobs, a classifier reaches a ROC AUC of 0.96, so cell density, staining or slide background may be helping. The scores do not prove that the model recognises sickled cells.
- **No patient information.** Photos of the same patient or slide could be in both the training and test sets.
- **One small dataset.** The model has not been tested anywhere else. This is a proof of concept, not a diagnostic tool.

The trained model is not stored in this repository. Run notebook 2 to create `models/resnet50_unboxed.h5`.

## 📝 License
This project is licensed under the MIT License.

## 🙏 Acknowledgments
- Florence Tushabe, Samuel Mwesige, Kasule Vicent, Emmanuel Othieno, Sarah Musani, and team  
- Michigan Medicine — for commissioning and supporting this project  
- Kaggle dataset contributors  
- Soroti University and Kumi Hospital for image collection
