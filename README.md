
---

# 🛡️ CrossGuard AI  
**Cross-Domain Generalization for Scam Detection using NLP and Machine Learning**

> Can a text classification model trained on one type of deception generalize to completely different deception-related domains?

**CrossGuard AI** is an end-to-end NLP and machine learning project that investigates this question using seven domains from the DIFrauD benchmark.

The model is trained exclusively on **job scam** data and evaluated both in-domain and on six previously unseen domains: phishing, SMS, fake news, political statements, product reviews, and Twitter rumours.

---

### Live Demo

Try the deployed job-scam detector:  
**[Open CrossGuard AI](https://cross-domain-generalization-for-scam-detection.streamlit.app/)**

The application allows users to:
- Paste a job advertisement or upload a TXT/PDF file
- Receive a model-based risk assessment
- Review common warning patterns
- Follow a practical verification checklist
- Download the analysis result
- Compare recent checks within the current session

> This is a research and portfolio demonstration. The output should **not** replace independent verification or be used as the sole basis for employment decisions.

---

### Project Motivation

Most text classification projects train and evaluate models on data from the same source. In the real world, however, deception changes across contexts. A fraudulent job posting, a phishing email, a misleading product review, and a false political statement may all be deceptive — yet they use very different language, structure, and communication strategies.

This project therefore asks:

**How much of what a model learns about job scams can be transferred to other deception-related domains?**

The goal is not only strong in-domain performance, but also a clear understanding of **where and why generalization fails**.

---

### Key Findings

The final tuned **TF-IDF + LightGBM** model achieved:

| Domain                  | F1 Score |
|-------------------------|----------|
| Job scam (in-domain)    | **0.627** |
| Phishing                | 0.328    |
| SMS                     | 0.299    |
| Political statements    | 0.075    |
| Product reviews         | 0.050    |
| Twitter rumours         | 0.047    |
| Fake news               | 0.013    |

Relative to its in-domain performance, the model retained approximately:
- **52.3%** of F1 on phishing  
- **47.7%** on SMS  
- **< 12%** on the remaining domains  

Despite relatively high TF-IDF vocabulary coverage across most domains, performance dropped sharply outside job scams. This indicates that the core problem is not unknown vocabulary, but **domain-specific relationships** between language and deception that do not transfer.

**Main conclusion:**  
A model trained on one deception domain does **not** automatically learn universal indicators of deception.

---

### Dataset

The project uses the **DIFrauD** benchmark, which contains binary text-classification datasets from seven deception-related domains.

| Domain                | Description                              | Test records | Deceptive ratio |
|-----------------------|------------------------------------------|--------------|-----------------|
| job_scam              | Genuine and fraudulent job advertisements| 1,430        | 4.2%            |
| phishing              | Legitimate and phishing messages         | 1,528        | 39.8%           |
| sms                   | Genuine and deceptive SMS messages       | 658          | 19.5%           |
| fake_news             | Genuine and fake news articles           | 2,046        | 43.2%           |
| political_statements  | Genuine and deceptive political claims   | 1,250        | 64.4%           |
| product_reviews       | Genuine and deceptive product reviews    | 2,098        | 50.0%           |
| twitter_rumours       | Non-rumours and rumours from Twitter     | 579          | 34.0%           |

Each domain provides predefined train / validation / test splits.  
Labels: `0` = Genuine, `1` = Deceptive.

The model-selection pipeline uses only the job-scam training and validation data. All test splits are reserved for final evaluation.

---

### Machine Learning Pipeline

The full workflow includes:

1. Dataset validation  
2. Exploratory data analysis  
3. Duplicate and split-overlap analysis  
4. Text normalization  
5. TF-IDF vectorization  
6. Baseline modelling  
7. Classical machine learning  
8. Hyperparameter optimization (Optuna)  
9. Transformer modelling (DistilBERT)  
10. Explainability and error analysis (SHAP)  
11. Cross-domain evaluation  
12. Interactive deployment (Streamlit)

---

### Evaluation Strategy

The primary metric is **deceptive-class F1**, chosen because the job-scam dataset is highly imbalanced (only ~4.2% deceptive examples) and both error types are costly:

- Low precision → false alarms  
- Low recall → missed scams  

Additional metrics: Precision, Recall, Balanced Accuracy, Macro F1, ROC-AUC, and PR-AUC (particularly useful under severe class imbalance).

---

### Model Comparison (Job-scam validation set)

| Model                              | Precision | Recall | F1    | PR-AUC |
|------------------------------------|-----------|--------|-------|--------|
| Majority class                     | 0.000     | 0.000  | 0.000 | —      |
| TF-IDF + Logistic Regression       | 1.000     | 0.183  | 0.310 | —      |
| Balanced TF-IDF + Logistic Regression | 0.407  | 0.783  | 0.536 | —      |
| TF-IDF + Complement Naive Bayes    | 0.700     | 0.117  | 0.200 | 0.299  |
| Balanced TF-IDF + Linear SVM       | 0.623     | 0.717  | 0.667 | 0.722  |
| Balanced TF-IDF + LightGBM         | 0.755     | 0.667  | 0.708 | 0.768  |
| **Tuned TF-IDF + LightGBM**        | **0.774** | **0.683** | **0.726** | 0.754 |
| Weighted DistilBERT                | 0.652     | 0.750  | 0.698 | 0.761  |

The tuned LightGBM pipeline was selected as the final model.

---

### Cross-Domain Evaluation

After final training on cleaned job-scam development data, the model was evaluated on every domain’s predefined test set:

| Test Domain             | Precision | Recall | F1    | PR-AUC |
|-------------------------|-----------|--------|-------|--------|
| Job scam (in-domain)    | 0.762     | 0.533  | 0.627 | 0.698  |
| Phishing                | 0.787     | 0.207  | 0.328 | 0.629  |
| SMS                     | 0.475     | 0.219  | 0.299 | 0.334  |
| Political statements    | 0.604     | 0.040  | 0.075 | 0.655  |
| Product reviews         | 0.459     | 0.027  | 0.050 | 0.511  |
| Twitter rumours         | 0.294     | 0.025  | 0.047 | 0.327  |
| Fake news               | 0.462     | 0.007  | 0.013 | 0.465  |

**Interpretation**  
Partial transfer occurs on phishing and SMS — domains that share some direct-message and call-to-action patterns with job scams.  
On all other domains, recall collapses almost completely. The model has learned a strongly domain-specific decision boundary.

Vocabulary coverage remains high (72–90%) even on poorly performing domains, confirming that the failure is driven more by **concept shift** than by unknown words.

---

### Explainability & Error Analysis

SHAP (global + local) and detailed error analysis showed that:

- The model sometimes flags legitimate administrative / data-entry roles as suspicious because their language overlaps with common scam templates.
- It can miss polished, professional-looking fraudulent postings that lack obvious scam cues.
- Performance relies partly on recurring domain-specific templates rather than a universal notion of deception.

---

### Streamlit Application

The deployed demo includes:

- Manual text input + example  
- TXT / PDF upload  
- Live word-count guidance  
- Suspicion score and risk-level card  
- Practical warning-pattern summary  
- Verification checklist  
- Downloadable result  
- Session history  
- English / Ukrainian interface  
- Mobile-friendly layout  
- Explicit model limitations

---
### Repository Structure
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
### Installation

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

### Limitations

- Trained only on the job-scam domain  
- Highly imbalanced deceptive class  
- Decision threshold not calibrated per deployment context  
- Cross-domain label definitions may not be perfectly equivalent  
- TF-IDF captures limited semantic and long-range context  
- High vocabulary coverage ≠ transferable decision boundaries  
- Not a universal fraud detector  

---

### Future Work

Possible extensions:
- Domain-adversarial training  
- Multi-domain fine-tuning  
- Threshold and probability calibration  
- Uncertainty estimation  
- Multilingual detection  
- LLM-generated explanations  
- Retrieval-augmented verification  
- FastAPI serving + multi-agent investigation workflows  

---

### Summary

This project demonstrates a complete machine-learning workflow: careful data handling, imbalanced classification, classical and transformer modelling, hyperparameter optimization, explainability, rigorous cross-domain evaluation, and deployment.

The most important result is not that the model generalizes — **it does not**.  
The main contribution is measuring and explaining the **boundaries** of that generalization.

---

**License**  
Educational, research, and portfolio use.  
Dataset usage remains subject to the original DIFrauD terms.

---

