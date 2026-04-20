# Emotion Classification Project using GoEmotions Dataset

## Overview
This project focuses on multi-label emotion classification from text using the GoEmotions dataset by Google. The dataset contains approximately 58,000 Reddit comments labeled with one or more of 28 emotions (e.g., admiration, amusement, anger, neutral, etc.). The goal is to build models that detect emotions in text, handling challenges like class imbalance and multi-label predictions.

The project progresses through:
- Data exploration and preprocessing.
- Baseline modeling with traditional ML (Random Forest with TF-IDF).
- Advanced modeling with transformers (fine-tuned DistilBERT).

Key challenges addressed:
- Multi-label classification (texts can have multiple emotions).
- Class imbalance (e.g., "neutral" is dominant; rare emotions like "grief" are underrepresented).
- Text cleaning (handling emojis, contractions, acronyms, URLs, etc.).

## Dataset
- **Source**: GoEmotions dataset (Google Research).
- **Size**: ~58k samples.
- **Labels**: 28 emotions + neutral (multi-label, binary per emotion).
- **Features**: Text comments from Reddit, with additional columns for clarity (e.g., `example_very_unclear`).
- **Preprocessing**: Custom cleaning function handles demojization, contraction expansion, acronym correction, punctuation spacing, URL/token replacement, and removal of non-alphanumeric characters. Stopwords are excluded during analysis/tokenization.
- **Splits**: Stratified 75% train, 12.5% validation, 12.5% test using MultilabelStratifiedShuffleSplit.

Download the dataset from the original source or use the provided `GoEmotions_Original.csv` (not included in this repo; load via pandas).

## Requirements
- Python 3.9+ (tested on 3.9-3.10).
- Libraries (install via `pip install -r requirements.txt`):
  - pandas
  - numpy
  - scikit-learn (for metrics, splits, TF-IDF, RandomForest)
  - torch (PyTorch for DistilBERT)
  - transformers (Hugging Face for tokenizer and model)
  - matplotlib & seaborn (for visualizations)
  - tqdm (progress bars)
  - emoji & contractions (text cleaning)
  - joblib (model saving/loading)
  - iterstrat (multilabel stratified splits)
  - wordcloud (for visualizations in EDA)

Example `requirements.txt`:
```
pandas
numpy
scikit-learn
torch
transformers
matplotlib
seaborn
tqdm
emoji
contractions
joblib
iterstrat
wordcloud
```

GPU recommended for DistilBERT training (uses CUDA if available).

## Project Structure
The project consists of Jupyter notebooks (`.ipynb`) files:

1. **1_GoEmotionsDataAnalysis.ipynb**:
   - Data loading from `GoEmotions_Original.csv`.
   - Exploratory Data Analysis (EDA):
     - Dataset statistics (shape, duplicates, missing values).
     - Emotion distribution (bar plots, pie charts).
     - Text length analysis (histograms, boxplots).
     - Cardinality (number of emotions per text).
     - Word clouds and top words per emotion.
     - Correlation heatmap between emotions.
   - Data cleaning: Custom `clean_text` function for preprocessing (emojis, contractions, acronyms, repeated letters, URLs, etc.).
   - Saves preprocessed data as `GoEmotions_preProcessed.csv`.

2. **2_GoEmotionsBaseLine.ipynb**:
   - Loads preprocessed data.
   - Baseline modeling for multi-label classification.
   - Features: Custom TF-IDF with simple tokenizer, lemmatizer, and stopword removal.
   - Model: Random Forest (multi-label via OneVsRest or native support).
   - Evaluation: Micro/Macro F1 (~0.27 Micro F1), Hamming Loss, etc.
   - Saves model (`baseline_rf_model.pkl`), vocabulary (`vocab.pkl`), and document frequencies (`doc_freq.pkl`).
   - Example predictions on test texts.
   - Conclusion: Baseline is learnable but limited; suggests transformers for improvement.

3. **3_DistilBert.ipynb**:
   - Loads preprocessed data.
   - Advanced modeling with DistilBERT (distilled BERT from Hugging Face: lighter, faster).
   - Tokenization: `distilbert-base-uncased` tokenizer (max length 128).
   - Model: Custom classifier head on DistilBERT (768 hidden size, sigmoid output for multi-label).
   - Training: AdamW optimizer, BCEWithLogitsLoss, class weights for imbalance.
   - Hyperparameters: Batch size 16, epochs 5, LR 2e-5.
   - Evaluation: Micro/Macro F1, ROC-AUC, precision-recall per class; compares to baselines (significant improvement).
   - Inference: Predict function with top-k emotions and probabilities.
   - Saves fine-tuned model (`distilbert_emotion_classifier.pth`).
   - Example predictions on sample texts.

## Usage
1. Clone the repo or download the notebooks.
2. Install dependencies: `pip install -r requirements.txt`.
3. Place `GoEmotions_Original.csv` in the working directory (or update paths).
4. Run notebooks in order:
   - Start with `1_GoEmotionsDataAnalysis.ipynb` for EDA and preprocessing.
   - Then `2_GoEmotionsBaseLine.ipynb` for baselines.
   - Finally `3_DistilBert.ipynb` for transformer model (GPU accelerates training ~10-20x).
5. For inference:
   - Load saved models and use `predict_emotions` functions.
   - Example in DistilBERT notebook: Predict top-3 emotions with probabilities.

Training DistilBERT:
- ~30-60 minutes per epoch on GPU (RTX 3050 tested).
- Monitor validation loss/F1.

## Results
- **Baseline (Random Forest + TF-IDF)**: Micro F1 ~0.27, Macro F1 ~0.19. Struggles with rare classes.
- **DistilBERT**: Micro F1 ~0.45-0.50 (improvement of ~70-85%), better on imbalanced classes due to contextual embeddings.
- Metrics: Focus on Micro/Macro F1 for multi-label; Exact Match Ratio low due to multi-label nature.
- Visuals: Included in notebooks (e.g., confusion matrices, precision-recall curves).

## Future Work
- Experiment with other transformers (BERT-base, RoBERTa).
- Advanced imbalance handling (focal loss, oversampling).
- Ensemble baselines with transformers.
- Deploy as API (e.g., via FastAPI/Hugging Face Spaces).
- Extend to other datasets (e.g., SemEval emotions).

## Acknowledgments
- GoEmotions dataset: Google Research.
- Hugging Face Transformers library.
- Inspired by multi-label classification tutorials on Kaggle/Hugging Face.