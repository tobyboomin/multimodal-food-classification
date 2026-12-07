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

## Tools and libraries

Python, Google Colab, pandas, NumPy, PyTorch, torchvision, sentence-transformers, scikit-learn, Pillow, Matplotlib, tqdm, and joblib.

## How to run

1. Open `ML_Project_Dataset.ipynb` in Google Colab.
2. Obtain `food_multimodal_subset_1600.zip` from the project dataset supplied with the submission.
3. Run the notebook's upload cell and select the ZIP file. Wait for the upload to finish.
4. Run the remaining cells in order. The notebook extracts the dataset into `/content/food_dataset`, trains the models, and displays evaluation results. Internet access is needed to download pretrained encoders and install sentence-transformers.
5. Run the final export cells to generate and download `food_classification_model.zip`.
6. If the interactive demo cell is included in your notebook version, run it, upload a food image, and enter its ingredients to obtain category probability scores.

The exported model ZIP contains the trained classifier, category labels, configuration, and evaluation results. The pretrained encoders are loaded separately by the notebook.

## Limitations and future work

The category labels were generated using title keywords and may contain errors. Repeated recipe titles across dataset splits create a potential leakage risk. Some dishes also fit multiple categories. Future work includes auditing labels, grouping related recipes before splitting, testing stronger image encoders, and completing evaluation on an independent set of 16 dishes. The full external test accuracy is not reported here because it has not been verified.

## Data attribution

The original recipe dataset is sourced from Epicurious through Kaggle. Consult the source dataset's license and image usage terms before redistributing its contents. External test images should also be attributed to their original sources where applicable.
