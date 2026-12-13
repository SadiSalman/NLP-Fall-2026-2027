# CineSent: A Natural Language Processing Approach to Movie Review Sentiment Analysis

## Overview
**CineSent** is a controlled, reproducible NLP pipeline for binary sentiment classification on the **IMDb 50K Movie Reviews** dataset. Rather than relying on heavy, opaque transformer architectures, this project evaluates how far transparent, lightweight classical text representations and linear classifiers can go under strict data-leakage controls, validation-driven pipeline selection, and post-hoc feature and error inspection.

---

## Author
* **Salman Sadi**

---

## Dataset & Split Protocol
* **Source:** IMDb Dataset of 50K Movie Reviews (Kaggle)
* **Raw Size & Balance:** 50,000 reviews (25,000 positive / 25,000 negative)
* **Deduplication:** 418 duplicate/missing reviews removed prior to splitting to prevent cross-split leakage, leaving **49,582** unique reviews
* **Stratified Split (`seed = 42`):**
  * **Training (70%):** 34,707 reviews
  * **Validation (15%):** 7,437 reviews
  * **Test (15%):** 7,438 reviews

---

## Methodology

### 1. Preprocessing Pipeline Comparison
Two reusable preprocessing pipelines were implemented and compared on the validation set using TF-IDF and Multinomial Naive Bayes:
1. Missing and duplicate removal
2. Word tokenization (`nltk.word_tokenize`)
3. Lowercase conversion
4. Punctuation removal
5. English stop-word removal (`nltk.corpus.stopwords`)
6. WordNet synonym substitution (first distinct lemma of the first synset)
7. **Morphological Normalization:**
   * **Pipeline P1 (Selected):** `WordNetLemmatizer` — Validation Macro-F1: **0.8560** (Vocab size: 93,618)
   * **Pipeline P2:** `PorterStemmer` — Validation Macro-F1: **0.8540** (Vocab size: 84,408)
8. Token re-joining and binary label encoding (`negative = 0`, `positive = 1`)

### 2. Text Representations (Fitted on Training Split Only)
* **Bag-of-Words (BoW):** Unigram counts via `CountVectorizer`
* **TF-IDF:** Unigram term weights via `TfidfVectorizer`
* **Word2Vec:** 100-dimensional `gensim` embeddings (`window = 5`, `min_count = 2`, `seed = 42`), averaged per review (with zero-vector fallback)

### 3. Classifiers
* **Majority-Class Baseline:** `DummyClassifier` (`strategy="most_frequent"`)
* **Multinomial Naive Bayes:** Evaluated on BoW and TF-IDF ($\alpha = 1.0$)
* **Logistic Regression:** Evaluated on BoW, TF-IDF, and Averaged Word2Vec ($C = 1.0$, `max_iter = 1000`, `random_state = 42`)

---

## Held-Out Test Set Results

| Representation + Classifier | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Majority-Class Baseline | 0.5019 | 0.2509 | 0.5000 | 0.3342 |
| BoW + Multinomial NB | 0.8492 | 0.8496 | 0.8492 | 0.8491 |
| TF-IDF + Multinomial NB | 0.8579 | 0.8580 | 0.8579 | 0.8579 |
| BoW + Logistic Regression | 0.8837 | 0.8840 | 0.8837 | 0.8837 |
| **TF-IDF + Logistic Regression** | **0.8946** | **0.8951** | **0.8945** | **0.8946** |
| Word2Vec + Logistic Regression | 0.8371 | 0.8372 | 0.8370 | 0.8370 |

* **Best Model Confusion Matrix (TF-IDF + Logistic Regression):** 3,251 True Negatives, 3,403 True Positives, 454 False Positives, and 330 False Negatives (6,654 / 7,438 correct predictions).

---

## Key Findings, Error Analysis & Limitations
* **Feature Interpretability & Dataset Artifacts:** Inspecting Multinomial Naive Bayes log-probability ratios revealed genuine sentiment terms (`unflawed`, `unfunny`, `atrocious`, `waste`) alongside dataset artifacts—such as collapsed numeric rating fragments (`710`, `810`, `910`, `1010`, `210`, `310`, `410`) and proper nouns (`matthau`, `ponyo`, `boll`, `uwe`).
* **Common Error Modes:** Qualitative review of misclassified test samples highlighted mixed-sentiment reviews, minor pacing critiques within otherwise positive reviews, short/context-poor reviews, and informal slang (e.g., `"bore-snore"`).
* **Known Pipeline Limitations:** Unstripped HTML tags (`<br />` becoming `"br"` and mapped to `"bromine"` during synset replacement), removal of negation words (`not`, `no`) by default stop-word lists, lack of POS tagging during lemmatization/synonym replacement, and evaluation on a single seeded split without hyperparameter tuning.
```[cite: 2, 3, 4, 5, 6]
