# 🛡️ CrossGuard AI

### Cross-Domain Generalization for Scam Detection using NLP and Machine Learning

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://cross-domain-generalization-for-scam-detection.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-02569B)](https://lightgbm.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

> Can a text classification model trained on one type of deception generalize to completely different deception-related domains?

CrossGuard AI is an end-to-end NLP and machine learning project that investigates this question using seven domains from the DIFrauD benchmark.

The main model is trained exclusively on job scam data and evaluated both in-domain and on six previously unseen domains: phishing, SMS, fake news, political statements, product reviews, and Twitter rumours.

## 🚀 Live Demo

Try the deployed job scam detector:

### [Open CrossGuard AI](https://cross-domain-generalization-for-scam-detection.streamlit.app/)

The application allows users to:

- paste a job advertisement;
- upload a TXT or PDF file;
- receive a model-based risk assessment;
- review common warning patterns;
- follow a practical verification checklist;
- download the result;
- compare recent checks during the current session.

> The application is a research and portfolio demonstration. Its output should not replace independent verification or be used as the sole basis for employment decisions.

---

## 🎯 Project Motivation

Most text classification projects train and test a model on data from the same source.

However, real-world deception changes across contexts. A fraudulent job advertisement, phishing email, misleading product review, and false political statement may all be deceptive, but they use different language, structure, and communication strategies.

This project therefore investigates:

> **How much of what a model learns about job scams can be transferred to other deception-related domains?**

The objective is not only to achieve strong in-domain performance, but also to identify where and why generalization fails.

---

## 🔍 Key Findings

The final tuned TF-IDF + LightGBM model achieved:

- **0.627 F1** on the independent job scam test set;
- **0.328 F1** on phishing;
- **0.299 F1** on SMS;
- below **0.08 F1** on the remaining external domains.

The model retained approximately:

- **52.3%** of its in-domain F1 on phishing;
- **47.7%** on SMS;
- less than **12%** on political statements, product reviews, Twitter rumours, and fake news.

Despite relatively high TF-IDF vocabulary coverage across most domains, performance deteriorated sharply outside job scams.

This suggests that the primary problem is not simply unknown vocabulary. Instead, the model learned domain-specific relationships between language and deception that did not remain stable across domains.

### Main conclusion

> A model trained on one deception domain does not automatically learn universal indicators of deception.

---

## 📚 Dataset

The project uses the **DIFrauD** benchmark, which contains binary text-classification datasets from seven deception-related domains.

| Domain | Description | Test records | Deceptive ratio |
|---|---|---:|---:|
| `job_scam` | Genuine and fraudulent job advertisements | 1,430 | 4.2% |
| `phishing` | Legitimate and phishing messages | 1,528 | 39.8% |
| `sms` | Genuine and deceptive SMS messages | 658 | 19.5% |
| `fake_news` | Genuine and fake news articles | 2,046 | 43.2% |
| `political_statements` | Genuine and deceptive political claims | 1,250 | 64.4% |
| `product_reviews` | Genuine and deceptive product reviews | 2,098 | 50.0% |
| `twitter_rumours` | Non-rumours and rumours from Twitter | 579 | 34.0% |

Each domain includes predefined:

- `train`
- `validation`
- `test`

splits.

Binary labels:

- `0` — Genuine
- `1` — Deceptive

The model-selection pipeline uses the job scam training and validation data. The predefined test splits are reserved for final evaluation.

---

## 🧠 Machine Learning Pipeline

```mermaid
flowchart TD
    A["DIFrauD: 7 domains"] --> B["Dataset validation and EDA"]
    B --> C["Job scam preprocessing"]
    C --> D["TF-IDF feature extraction"]
    D --> E["Baseline and classical models"]
    E --> F["Optuna tuning"]
    F --> G["DistilBERT comparison"]
    G --> H["SHAP and error analysis"]
    H --> I["Cross-domain evaluation"]
    I --> J["Streamlit application"]
```

The workflow includes:

1. dataset validation;
2. exploratory data analysis;
3. duplicate and split-overlap analysis;
4. text normalization;
5. TF-IDF vectorization;
6. baseline modelling;
7. classical machine learning;
8. hyperparameter optimization;
9. transformer modelling;
10. explainability and error analysis;
11. cross-domain testing;
12. interactive deployment.

---

## 📊 Exploratory Data Analysis

The EDA was performed across all seven domains and covered:

- dataset and split sizes;
- class distributions;
- text-length distributions;
- missing values and duplicates;
- overlap between dataset splits;
- frequent words by domain;
- class-specific words in job postings;
- bigram distributions;
- word clouds;
- cross-domain vocabulary similarity.

The analysis revealed substantial differences between domains in:

- class balance;
- document length;
- communication style;
- dominant topics;
- vocabulary;
- deceptive-class prevalence.

The job scam domain is particularly imbalanced, with deceptive examples representing only about 4.2% of the test data. Therefore, accuracy alone is not an appropriate model-selection metric.

---

## 🧹 Preprocessing

The preprocessing pipeline for the job scam domain includes:

- validation of required columns and labels;
- missing-text handling;
- whitespace normalization;
- removal of exact duplicates;
- analysis of train/validation/test overlap;
- preservation of predefined dataset splits;
- creation of a cleaned text feature.

Duplicate removal changed the training set from:

| Split | Before | After | Removed |
|---|---:|---:|---:|
| Train | 11,436 | 11,428 | 8 |
| Validation | 1,429 | 1,429 | 0 |
| Test | 1,430 | 1,430 | 0 |

The final production pipeline was trained on **12,856 job scam records** from the cleaned training and validation data after excluding known overlap.

---

## 📏 Evaluation Strategy

The primary metric is the **F1 score for the deceptive class**.

F1 is used because the job scam dataset is highly imbalanced and both error types matter:

- low precision creates false scam alerts;
- low recall allows deceptive postings to remain undetected.

Additional metrics include:

- precision;
- recall;
- balanced accuracy;
- macro F1;
- ROC-AUC;
- PR-AUC.

PR-AUC is especially useful for evaluating ranking quality under severe class imbalance.

### Data usage

| Dataset split | Purpose |
|---|---|
| Training | Model fitting and cross-validation |
| Validation | Model comparison, tuning and threshold-independent analysis |
| Test | Final in-domain and cross-domain evaluation |

The test sets were not used to select the final model.

---

## 🤖 Model Comparison

The following results were obtained on the job scam validation set.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Majority class | 0.000 | 0.000 | 0.000 | — |
| TF-IDF + Logistic Regression | 1.000 | 0.183 | 0.310 | — |
| Balanced TF-IDF + Logistic Regression | 0.407 | 0.783 | 0.536 | — |
| TF-IDF + Complement Naive Bayes | 0.700 | 0.117 | 0.200 | 0.299 |
| Balanced TF-IDF + Linear SVM | 0.623 | 0.717 | 0.667 | 0.722 |
| Balanced TF-IDF + LightGBM | 0.755 | 0.667 | 0.708 | 0.768 |
| **Tuned TF-IDF + LightGBM** | **0.774** | **0.683** | **0.726** | **0.754** |
| Weighted DistilBERT | 0.652 | 0.750 | 0.698 | 0.761 |

The tuned LightGBM pipeline was selected because it achieved the best deceptive-class F1 while maintaining a comparatively strong balance between precision and recall.

The DistilBERT model produced higher recall but did not outperform the tuned classical pipeline on the primary metric.

---

## ⚙️ Hyperparameter Tuning

LightGBM was optimized with **Optuna** using stratified cross-validation.

The search covered parameters such as:

- number of estimators;
- learning rate;
- number of leaves;
- maximum tree depth;
- minimum child samples;
- row and feature subsampling;
- L1 regularization;
- L2 regularization.

The optimization objective was deceptive-class F1.

The tuned model improved validation F1 from **0.708** to **0.726**.

---

## 🌐 Cross-Domain Evaluation

After model selection, the final pipeline was trained on the available cleaned job scam development data and evaluated on the predefined test split of every domain.

| Train domain | Test domain | Precision | Recall | F1 | PR-AUC |
|---|---|---:|---:|---:|---:|
| Job scam | **Job scam** | **0.762** | **0.533** | **0.627** | **0.698** |
| Job scam | Phishing | 0.787 | 0.207 | 0.328 | 0.629 |
| Job scam | SMS | 0.475 | 0.219 | 0.299 | 0.334 |
| Job scam | Political statements | 0.604 | 0.040 | 0.075 | 0.655 |
| Job scam | Product reviews | 0.459 | 0.027 | 0.050 | 0.511 |
| Job scam | Twitter rumours | 0.294 | 0.025 | 0.047 | 0.327 |
| Job scam | Fake news | 0.462 | 0.007 | 0.013 | 0.465 |

### Interpretation

The model transfers partially to phishing and SMS, probably because these domains share some direct-message and call-to-action patterns with fraudulent job advertisements.

Generalization to fake news, political statements, product reviews, and Twitter rumours is extremely limited.

Across most external domains, recall collapses. The model predicts only a small fraction of deceptive records as deceptive, demonstrating a strong domain-specific decision boundary.

---

## 🧪 Vocabulary Coverage vs Performance

The project also measured how much of each domain's text was represented in the final job scam TF-IDF vocabulary.

| Domain | Mean vocabulary coverage | F1 |
|---|---:|---:|
| Job scam | 97.9% | 0.627 |
| Product reviews | 90.0% | 0.050 |
| Phishing | 83.3% | 0.328 |
| Political statements | 82.2% | 0.075 |
| Fake news | 81.9% | 0.013 |
| SMS | 79.0% | 0.299 |
| Twitter rumours | 72.0% | 0.047 |

Product reviews achieved 90% vocabulary coverage but only 0.050 F1. Fake news achieved more than 81% coverage but only 0.013 F1.

Therefore, vocabulary overlap alone is insufficient to explain cross-domain performance.

The model often recognizes individual words but has learned the wrong relationship between those words and the target label for a different domain. This is evidence of **concept shift** rather than only vocabulary shift.

---

## 🔎 Explainability and Error Analysis

The final LightGBM model was analyzed using:

- global feature importance;
- SHAP global explanations;
- SHAP summary plots;
- local SHAP waterfall plots;
- false-positive analysis;
- false-negative analysis;
- prediction confidence;
- text-length comparisons.

On the validation set, the tuned model produced:

| Result type | Records |
|---|---:|
| True negatives | 1,357 |
| False positives | 12 |
| False negatives | 19 |
| True positives | 41 |

### Observed patterns

The model sometimes classified legitimate administrative and data-entry roles as deceptive because their vocabulary resembled common scam templates.

It also missed some deceptive postings written in polished, professional language without obvious scam indicators.

This shows that the model relies partly on recurring domain-specific templates and occupational language rather than a universal representation of deception.

SHAP explanations were used to distinguish:

- features increasing the deceptive-class output;
- features decreasing the deceptive-class output;
- the strength of each feature's contribution;
- reasons behind individual incorrect predictions.

---

## 🖥️ Streamlit Application

The deployed application provides a user-friendly interface for job advertisement analysis.

### Features

- manual text input;
- suspicious-posting example;
- TXT and PDF upload;
- live word-count guidance;
- estimated suspicion score;
- risk-level card;
- practical warning-pattern summary;
- verification checklist;
- downloadable result;
- session history;
- Ukrainian and English interface options;
- mobile-friendly layout;
- model limitations and technical details.

The warning-pattern section is explicitly separated from the ML prediction. It provides general safety guidance and is not presented as a SHAP explanation of an individual prediction.

---

## 📁 Repository Structure

```text
Cross-Domain-Generalization-for-Scam-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── final_lightgbm_pipeline.joblib
│
├── notebooks/
│   ├── 01_dataset_overview.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline.ipynb
│   ├── 04_classical_ml.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   ├── 06_transformer.ipynb
│   ├── 07_explainability.ipynb
│   └── 08_cross_domain_evaluation.ipynb
│
├── reports/
│   └── results/
│       ├── cross_domain_test_results.csv
│       ├── cross_domain_summary.csv
│       ├── cross_domain_prediction_ratios.csv
│       ├── cross_domain_vocabulary_coverage.csv
│       └── cross_domain_coverage_performance.csv
│
├── src/
│
├── streamlit/
│   ├── app.py
│   └── requirements.txt
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/magdoch/Cross-Domain-Generalization-for-Scam-Detection.git
cd Cross-Domain-Generalization-for-Scam-Detection
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the application

Because the repository contains a local directory named `streamlit`, use the executable from the virtual environment:

```bash
./.venv/bin/streamlit run streamlit/app.py
```

On Windows:

```bash
.venv\Scripts\streamlit.exe run streamlit/app.py
```

The application will normally be available at:

```text
http://localhost:8501
```

---

## 🧰 Technology Stack

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- TF-IDF
- Logistic Regression
- Complement Naive Bayes
- Linear SVM
- LightGBM
- Optuna
- Hugging Face Transformers
- DistilBERT
- SHAP
- Streamlit
- Git and GitHub

---

## ⚠️ Limitations

- The final model was trained only on the job scam domain.
- The job scam dataset contains a very small deceptive class.
- The decision threshold was not separately optimized for every deployment context.
- Cross-domain label definitions may not be perfectly equivalent.
- TF-IDF does not fully represent semantic meaning or long-range context.
- High vocabulary coverage does not guarantee transferable label relationships.
- The model should not be treated as a universal fraud detector.
- Streamlit results should not replace company, recruiter, or job-offer verification.

---

## 🔮 Future Work

Potential extensions include:

- domain-adversarial training;
- multi-domain fine-tuning;
- transformer-based cross-domain evaluation;
- threshold calibration;
- probability calibration;
- domain-specific model routing;
- uncertainty estimation;
- multilingual scam detection;
- drift monitoring;
- company and recruiter verification;
- LLM-generated explanations;
- retrieval-augmented verification;
- FastAPI model serving;
- multi-agent fraud investigation workflows.

---

## 💼 Portfolio Summary

This project demonstrates:

- end-to-end machine learning workflow design;
- NLP feature engineering;
- imbalanced classification;
- baseline construction;
- classical and transformer model comparison;
- hyperparameter optimization;
- explainable AI;
- error analysis;
- data leakage prevention;
- cross-domain evaluation;
- critical interpretation of negative experimental results;
- model deployment with Streamlit.

The most important outcome is not that the model generalizes universally—it does not.

The main contribution is showing, measuring, and explaining the boundaries of that generalization.

---

## 👤 Author

**Mariia Soroka**

QA Analyst transitioning into Data Science and Machine Learning.

- GitHub: [magdoch](https://github.com/magdoch)
- Project repository: [Cross-Domain Generalization for Scam Detection](https://github.com/magdoch/Cross-Domain-Generalization-for-Scam-Detection)
- Live application: [CrossGuard AI](https://cross-domain-generalization-for-scam-detection.streamlit.app/)

---

## License

This project is intended for educational, research, and portfolio purposes.

Dataset usage remains subject to the original DIFrauD dataset terms and licenses.