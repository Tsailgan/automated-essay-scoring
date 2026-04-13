# Automated Essay Scoring (AES)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tsailgan/ML-automated-essay-scoring/blob/main/automated-essay-scoring.ipynb)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/Framework-Transformer%20%7C%20Scikit--Learn-blue)](https://huggingface.co/docs/transformers/index)

## 📌 Project Overview
Automated Essay Scoring (AES) leverages Natural Language Processing (NLP) to reduce teacher workload and provide students with instantaneous, objective feedback. 

This project explores robust and fair grading across multiple topics by comparing **LinearSVR** (based on TF-IDF and linguistic features) with **DistilBERT** (a state-of-the-art Transformer model).

## 📊 Methodology & Key Decisions

### 1. Data Processing
* **Dataset:** ~17,307 essays with scores ranging from 1 to 5.
* **Topic Clustering:** Since essay topics vary, I used **Sentence-BERT** for vector extraction and **K-Means** to cluster essays into 6 distinct topics, ensuring grading consistency within similar contexts.
* **Evaluation Metric:** The industry-standard **Quadratic Weighted Kappa (QWK)** was used as the primary metric, alongside MAE, RMSE, and Spearman correlation.

### 2. Feature Engineering (for SVR)
* **TF-IDF:** Word n-grams (1-2) and Character n-grams (3-5) to capture semantics and morphology.
* **Shallow Features:** Statistical metrics including word count, sentence count, Lexical Diversity (TTR), and punctuation ratios.

### 3. Model Architectures
* **Baseline (SVR):** LinearSVR optimized for high-dimensional sparse features.
* **Deep Learning (DistilBERT):** Fine-tuned `distilbert-base-uncased` for regression, leveraging self-attention to capture deep contextual meaning beyond simple word frequency.

---

## 📈 Performance Comparison
| Model | QWK | MAE | RMSE | Spearman |
| :--- | :--- | :--- | :--- | :--- |
| **DistilBERT** | **0.7662** | **0.4116** | **0.6772** | **0.7862** |
| LinearSVR | 0.7226 | 0.4802 | 0.7397 | 0.7173 |

### Key Findings:
* **Transformer Superiority:** DistilBERT outperformed SVR across all metrics, showing a **6% improvement in QWK**.
* **Interpretability (SHAP):** Attribution analysis shows the Transformer focuses on logical connectors (e.g., "cause", "important") and topic-specific keywords, rather than just length.
* **Ablation Study:** Removing statistical features (word count, etc.) significantly dropped SVR's performance (QWK 0.72 → 0.64), proving traditional models rely heavily on surface-level statistics.

---

## 🚀 Quick Start (Google Colab)
This project is fully self-contained and ready to run in the cloud.

1.  **Click the "Open In Colab" button above.**
2.  Ensure you have a GPU runtime enabled (Edit -> Notebook settings -> Hardware accelerator -> T4 GPU).
3.  Run the cells in `automated-essay-scoring.ipynb`.

## 🛠️ Future Work
* **Handling Long Text:** Implementing **Longformers** to overcome the 512-token limit of BERT.
* **Advanced Rhetoric:** Integrating modules to identify argumentative structures and rhetorical logic for more expert-like grading.

---

**Author:** Ligan Cai  
**Project Date:** 2026
