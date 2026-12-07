# Multimodal Food Classification

CIS 4397 | University of Houston | Group 1

## Project overview

This project classifies food into eight categories using a dish image and its ingredient list. We compare image-only, text-only, and multimodal approaches to determine whether combining both inputs improves classification.

## Dataset

We use a balanced subset of 1,600 recipes (200 per category) from the [Food Ingredients and Recipes Dataset with Images](https://www.kaggle.com/datasets/pes12017000148/food-ingredients-and-recipe-dataset-with-images). Each record includes an image, ingredients, and a category label derived from recipe titles. Titles are not used as model inputs.

Categories: Dessert/Baked, Drink/Cocktail, Salad, Soup/Stew, Pasta/Noodles, Meat & Poultry, Seafood, and Vegetable/Side.

The dataset is split into 1,120 training, 240 validation, and 240 test recipes using stratified sampling and random seed 42.

## Model architecture

- ResNet18: pretrained image encoder producing 512 features.
- MiniLM (all-MiniLM-L6-v2): pretrained text encoder producing 384 features.
- Weighted fusion: L2-normalize each embedding, multiply image features by 0.5, and concatenate to produce 896 features.
- Logistic regression: train a classifier on the combined features to predict one of eight categories.

Both encoders are frozen. The image weight is selected using validation macro-F1. The final classifier is trained on the combined training and validation sets.

## Results

| Model | Validation macro-F1 |
| --- | ---: |
| TF-IDF + logistic regression | 0.7227 |
| ResNet18 image-only | 0.3741 |
| MiniLM text-only | 0.7519 |
| Unweighted multimodal | 0.7407 |
| Weighted multimodal | 0.7889 |

### Held-out test results

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| MiniLM text-only | 67.92% | 0.6801 |
| Weighted multimodal | 72.92% | 0.7221 |

The weighted model correctly classified 175 of 240 test recipes. It improved accuracy by 5 percentage points over the MiniLM text-only model. This comparison does not establish a statistically significant improvement over TF-IDF.

### External test results

The saved multimodal classifier was evaluated without retraining on 16 selected dishes, two per category.

| Dataset | Correct | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Public held-out test | 175/240 | 72.92% | 0.7221 |
| External test | 15/16 | 93.75% | 0.9333 |

The only external error was Deviled Eggs (Vegetable/Side), predicted as Seafood with a model probability of 22.84%. The small, selected external sample does not establish generalization to all unseen dishes.

## Repository files

| File | Purpose |
| --- | --- |
| `ML_Project_Dataset_Updated.ipynb` | Training, ablation experiments, public test evaluation and interactive demo |
| `External_Test_Evaluation.ipynb` | Saved-model loading and external test evaluation |
| `food_classification_model.zip` | Trained classifier, configuration, categories and public test metrics |
| `test_data.zip` | External images, meta.csv and collection README |
| `external_confusion_matrix.png` | External test confusion matrix |
| `external_test_results.csv` | Dish-level predictions and scores |
| `requirements.txt` | Python dependencies |

## Setup

Clone the repository or download it using GitHub's Code > Download ZIP option.

```bash
git clone https://github.com/tobyboomin/multimodal-food-classification.git
cd multimodal-food-classification
pip install -r requirements.txt
```

The notebooks are designed for Google Colab (Python 3). In Colab, upload `requirements.txt` and run `%pip install -r requirements.txt` if dependencies are missing. Internet access is required to download pretrained encoders. A GPU is optional. The notebooks use Colab-specific upload/download utilities and `/content/` paths, so they are not directly runnable as local Python scripts.

## How to run

### Option 1: Evaluate the saved model (no retraining)

1. Open `External_Test_Evaluation.ipynb` in Google Colab.
2. Run the first cell and upload `food_classification_model.zip` and `test_data.zip` together.
3. Run the remaining cells in order to restore the classifier and encoders, define `predict_multimodal()`, evaluate all 16 dishes, and export the confusion matrix and results CSV.
4. The expected results from the completed evaluation are 93.75% accuracy and 0.9333 macro-F1.

### Option 2: Reproduce training and run the interactive demo

1. Open `ML_Project_Dataset_Updated.ipynb` in Google Colab.
2. Obtain the exact `food_multimodal_subset_1600.zip` from the project team. The original Kaggle dataset alone is not the prepared subset. The subset is a separate required input and is not confirmed to be included in this repository.
3. Run the upload cell and select the training ZIP. Run the remaining training and evaluation cells in order.
4. Run the model export cells to generate `food_classification_model.zip`.
5. Run the prediction function cell and interactive demo cell. Upload a dish image and enter its ingredients to view the predicted category and probability scores.

### Prediction entry point

Both notebooks define `predict_multimodal(image_path, ingredients)`. Run the model initialization and function definition cells first. In the external evaluation notebook, for example:

```python
prediction, confidence = predict_multimodal(
    image_path,  # path to an existing food image
    "peaches, sugar, flour, butter, cinnamon"
)
print(prediction, confidence)
```

The external evaluation function returns the predicted category and its model probability. These probabilities are not calibrated estimates of correctness.

## Verification and known issues

The saved-model evaluation was successfully run in a separate Colab notebook on all 16 external samples. A complete run directly from a fresh GitHub clone has not yet been verified. Training requires the separately supplied prepared dataset. Dependency versions are not pinned, and saved scikit-learn models may require compatible library versions. Colab runtime files are temporary; upload the required ZIP files again after a runtime reset. Use Chrome if browser uploads fail.

## Limitations and future work

Category labels were generated using title keywords and may contain errors. Repeated recipe titles across dataset splits create a potential leakage risk. Some dishes fit multiple categories. The external set is small, selected rather than randomly sampled, and its independence from the training data has not been independently verified. Future work includes auditing labels, grouping related recipes before splitting, testing stronger image encoders, and evaluating a larger external dataset.

## Data attribution

The original recipe dataset is sourced from Epicurious through Kaggle. Consult the source dataset's license and image usage terms before redistributing its contents. Some external images were obtained online. Individual source URLs, licenses and consent have not been verified; confirm redistribution rights before making these images publicly available. See the collection README inside `test_data.zip`.
