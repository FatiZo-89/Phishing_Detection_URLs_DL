# Phishing URL Detection with Deep Learning

Character-level **LSTM** and **BiLSTM** classifiers that tell phishing URLs from legitimate ones, compared on the same data and served through a **Streamlit** demo app.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Notebook](https://img.shields.io/badge/Google%20Colab-notebook-F9AB00?logo=googlecolab&logoColor=white)

Built during my internship at the Digital & AI pole of the Cité des Métiers et des Compétences (CMC) Casablanca-Settat (OFPPT).

## Overview

A phishing URL is often recognisable from its raw characters alone: odd separators, long random strings, lookalike domains. Instead of hand-crafting features, this project feeds the **URL string itself** to recurrent networks, one character at a time, and compares two architectures:

- **LSTM**, used as the baseline
- **BiLSTM**, which reads each URL in both directions

A DistilBERT (Transformer) model is planned as a third point of comparison.

## Pipeline

![Pipeline](assets/pipeline-phishing-detection.png)

## Dataset

`phishing_features.csv`: **160,064 URLs** and 13 columns (`url`, `label`, `url_length`, `num_dots`, `has_https`, `has_ip`, `num_subdirs`, `num_params`, `suspicious_words`, `tld`, `special_char_count`, `digits_count`, `entropy`).

| Label | Meaning | Count | Share |
|---|---|---|---|
| 1 | Phishing | 159,244 | 99.49 % |
| 0 | Legitimate | 820 | 0.51 % |

The dataset is **extremely imbalanced**, which drives most of the design choices below. The models use only the raw `url` column; the handcrafted columns are used for exploratory analysis only.

> Dataset source: _add the link or reference here._

## Methodology

1. **Cleaning and EDA**: missing values (821 in `tld`), duplicates (none), class distribution, histograms of numeric features, correlation matrix. URLs without a scheme get `https://` prepended.
2. **Stratified split**: train 70 % (112,044), validation 15 % (24,010), test 15 % (24,010), `random_state=42`.
3. **Class rebalancing on the training set only**: `RandomOverSampler(sampling_strategy=0.4)` raises the legitimate class from 574 to 44,588 URLs (train: 156,058 URLs, 71.4 % / 28.6 %). Validation and test sets keep the real distribution.
4. **Character-level tokenization**: Keras `Tokenizer(char_level=True, lower=True, oov_token='<OOV>')`, fitted on the training URLs only. Vocabulary size: 70.
5. **Padding**: sequences padded and truncated (`'pre'`) to **129** characters, the 95th percentile of training lengths.
6. **Training**: binary cross-entropy, Adam, validation-based early stopping with the best weights restored.
7. **Evaluation** on the untouched test set: confusion matrix, precision / recall / F1 per class, ROC curve and AUC.

## Models

| | LSTM (baseline) | BiLSTM |
|---|---|---|
| Architecture | Embedding(64) → LSTM(64) → Dropout(0.3) → Dense(1, sigmoid) | Embedding(64) → Bidirectional(LSTM(64)) → Dropout(0.3) → Dense(1, sigmoid) |
| Optimizer | Adam, lr = 0.001 | Adam, lr = 0.001 |
| Batch size | 2048 | 64 |
| Early-stopping patience | 5 | 3 |
| Parameters | 37,569 | – |

## Results

Test set: 24,010 URLs (123 legitimate, 23,887 phishing).

| | LSTM | BiLSTM |
|---|---|---|
| Legitimate: precision / recall / F1 | 0.81 / 0.95 / 0.88 | 0.82 / 0.95 / 0.88 |
| Phishing: precision / recall / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| AUC-ROC | 0.9996 | 0.9997 |
| Legitimate URLs flagged as phishing | 6 / 123 | 6 / 123 |
| Phishing URLs missed | 27 / 23,887 | 25 / 23,887 |

The two models are practically tied: the gap is two URLs out of 24,010. Because the minority class has only 123 test examples, each legitimate URL moves its recall by about 0.8 points, so the legitimate-class figures should be read with caution. Overall accuracy is not informative here (a model that always answers "phishing" would already reach 99.5 %), which is why the per-class metrics and AUC are reported.

## Demo app

`app.py` is a Streamlit interface built around the BiLSTM model: paste a URL, get the label and the phishing probability.

```bash
streamlit run app.py
```

The app expects `bilstm_phishing_model.keras`, `tokenizer.pkl` and `max_length.pkl` in the working directory.

<!-- Add a screenshot: ![App screenshot](assets/app-screenshot.png) -->

## Getting started

**Local**

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
streamlit run app.py
```

**Google Colab** (how the notebook was run)

1. Open `PHISHING_DETECTION_DL.ipynb` in Colab and upload the dataset.
2. Run all cells; the models, `tokenizer.pkl` and `max_length.pkl` are saved at the end.
3. Run the last cells to write `app.py`, install `streamlit` and `localtunnel`, and expose the app through a public URL.

## Project structure

```
├── PHISHING_DETECTION_DL.ipynb     # full pipeline: EDA → training → evaluation → app
├── app.py                          # Streamlit interface (BiLSTM)
├── requirements.txt
├── models/
│   ├── lstm_phishing_model.keras
│   ├── bilstm_phishing_model.keras
│   ├── tokenizer.pkl
│   └── max_length.pkl
├── assets/
│   └── pipeline-phishing-detection.png
└── README.md
```

## Limitations

- **Imbalance and small minority test set**: only 820 legitimate URLs in total, 123 in the test set.
- **Dataset realism**: several legitimate URLs look like placeholders (for example `safeexample100.net`) and some phishing URLs follow simple patterns (`/fish/`, `/lottery/`). Near-perfect scores may partly reflect such artefacts and may not carry over to real-world traffic.
- **Comparison setup**: the two models were trained with different batch sizes and patience values (see the Models table), so the comparison is indicative rather than strictly controlled.

## Roadmap

- [ ] Validate both models on an independent, more realistic phishing dataset
- [ ] Retrain LSTM and BiLSTM with identical hyperparameters
- [ ] Fine-tune DistilBERT and add it to the comparison
- [ ] Add a screenshot of the app and deploy it beyond Colab

## Author

**Fatima Zahra**: AI and data analytics. DTS in Artificial Intelligence (Assistant Data Analyst), CMC Casablanca-Settat (OFPPT).

[LinkedIn](https://www.linkedin.com/in/your-profile) · [Email](mailto:your.email@example.com)
