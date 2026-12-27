# Sickle Cell Disease Detection

A deep learning model that classifies microscope photos of blood smears as showing sickle cell disease or not, with heatmaps of what it looks at and an honest account of where it could be misled.

> **Not a diagnostic tool.** This is a proof of concept, tested on one small dataset. See [Limits](#limits).

![The same photo with the model's heatmap laid over it](docs/gradcam-unboxed.png)

*A held-out positive photo, the Grad-CAM heatmap, and the two combined. Warmer areas influenced the prediction more.*

## Results

The model was tested on 108 photos it had never seen (79 positive, 29 negative). Near-duplicates of training photos were kept out of the test set.

| Metric | Value | 95% interval |
|---|---|---|
| Accuracy | 94.4% | 88.4% to 97.4% |
| Sensitivity (recall) | 93.7% | 86.0% to 97.3% |
| Specificity | 96.6% | 82.8% to 99.4% |
| Precision | 98.7% | 92.8% to 99.8% |
| F1 score | 0.961 | 0.927 to 0.987 |
| ROC AUC | 0.993 | 0.981 to 1.000 |

Five-fold cross-validation on the 461 training photos gives a ROC AUC of 0.984 and a balanced accuracy of 93.9%.

![Confusion matrix, ROC curve and precision-recall curve on the held-out photos](docs/evaluation.png)

Five-fold cross-validation on the 461 training photos gives a ROC AUC of 0.984 and a balanced accuracy of 93.9%. Full numbers are in [`reports/model_metrics.json`](reports/model_metrics.json).

## Why this replaced an earlier 98.8% result
The first model was trained on positive photos with boxes drawn around the sickled cells, and it learned to spot the boxes. It flagged 98.6% of positives with boxes but only 29.9% without. The new model finds 93.7% of positives without boxes.

![The heatmap sits almost exactly on the drawn box](docs/gradcam-boxed.png)

*When a photo has a box, the attention goes straight to it.*

The older `*training_history.json` and `*training_log.csv` files in `reports/` belong to the earlier models.

## Limits
- **The photos give away more than cell shape.** Even with the cells blurred into blobs, a classifier reaches a ROC AUC of 0.96, so cell density, staining or slide background may be helping. The scores do not prove that the model recognises sickled cells.
- **No patient information.** Photos of the same patient or slide could be in both the training and test sets.
- **One small dataset.** The model has not been tested anywhere else. This is a proof of concept, not a diagnostic tool.

## How it works

1. Use only photos **without** annotation boxes, cropped to the centre of the slide, in four rotations.
2. Group near-duplicate photos, then split into training and test sets so that no group is in both.
3. Turn each photo into features with a ResNet50 pre-trained on ImageNet.
4. Fit a logistic classifier on those features, weighted for the imbalance between positive and negative photos, with settings chosen by cross-validation.
5. Check the held-out photos once, and use Grad-CAM to see which areas drive the predictions.

## Explore the notebooks

| Notebook | Contents |
|---|---|
| [1. Data exploration](notebooks/1_Data_Exploration_and_Preprocessing/Data_Exploration_and_Preprocessing.ipynb) | The photos and the class balance |
| [2. Model training](notebooks/2_Model_Training_Baseline_and_TransferLearning/Model_Training_Baseline_and_TransferLearning.ipynb) | Duplicate-safe split, cross-validation and training |
| [3. Evaluation](notebooks/3_Evaluation_and_ConfusionMatrix/Evaluation_and_ConfusionMatrix.ipynb) | Results on the held-out photos, with intervals |
| [4. Grad-CAM](notebooks/4_GradCAM_Visualization/GradCAM_Visualization.ipynb) | Heatmaps of what drives each prediction |

`notebooks/archive/` holds two early drafts, kept for reference.

## Run it

You need Python 3.10 to 3.12.

```bash
git clone https://github.com/VarunSUK/Sickle-Cell-Detector.git
cd Sickle-Cell-Detector
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Run notebook 2 first. It creates `models/resnet50_unboxed.h5`, which notebooks 3 and 4 need. The trained model is too large to store here.

## Data

The photos are in `Data/` and come from the [Sickle Cell Disease Dataset](https://www.kaggle.com/datasets/florencetushabe/sickle-cell-disease-dataset) collected in Uganda:

- **Positive:** 844 images, which are 422 photos, each with and without annotation boxes
- **Negative:** 147 photos

## Acknowledgments
- Florence Tushabe, Samuel Mwesige, Kasule Vicent, Emmanuel Othieno, Sarah Musani, and team  
- Michigan Medicine — for commissioning and supporting this project  
- Kaggle dataset contributors  
- Soroti University and Kumi Hospital for image collection

## License

The code is released under the [MIT License](LICENSE). The photos belong to the creators of the dataset.
