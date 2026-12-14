# ML Studio — Unified Machine Learning Prediction & Evaluation Suite

A comprehensive University Machine Learning Project implementing end-to-end data pipelines, exploratory data analysis, feature engineering, model training, validation-based hyperparameter tuning, unseen test evaluation, and a unified Streamlit GUI across three distinct data modalities:
1. **Part A — Numerical Data (Regression):** Medical Insurance Cost Prediction.
2. **Part B — Image Data (Classification & Clustering):** 5-Class Fruit Recognition using HOG, HSV Color Histograms, PCA, Logistic Regression, KNN, and K-Means.
3. **Part C — Text Data (Classification):** SMS Spam Detection using Text Normalization, TF-IDF Vectorization, Logistic Regression, and Linear SVM.

---

## 🛠️ Installation & Setup

1. **Activate your Python environment** (Python 3.10+ recommended):
   ```bash
   # On Windows PowerShell:
   .\venv\Scripts\activate
   # On macOS / Linux:
   source venv/bin/activate
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Required packages:* `streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `pillow`, `scikit-image`.

---

## 🚀 Launching the Unified GUI

Run the application from the project root using either command:

```bash
streamlit run app.py
```
*or*
```bash
streamlit run gui/app.py
```

Once launched, navigate to `http://localhost:8501` in your web browser.

---

## 📁 System Architecture & Artifacts

The system automatically resolves model artifacts from either the central `models/` directory or individual part subfolders:

```text
ML-Project/
├── app.py                                # Root application launcher
├── requirements.txt                      # Complete pinned dependencies
├── README.md                             # Documentation & presentation guide
├── models/                               # Unified serialized model artifacts
│   ├── part_a_preprocessor.joblib        # Part A: ColumnTransformer (StandardScaler + OneHotEncoder)
│   ├── part_a_linear_regression.joblib   # Part A: Ordinary Least Squares Linear Regression
│   ├── part_a_knn.joblib                 # Part A: K-Nearest Neighbors Regressor (k=3)
│   ├── part_b_meta.joblib                # Part B: Classes, image size, HOG params, cluster map
│   ├── part_b_scaler.joblib              # Part B: StandardScaler for 1,812 extracted features
│   ├── part_b_pca.joblib                 # Part B: PCA (1,812 -> 322 components, 95% variance)
│   ├── part_b_logistic_regression.joblib # Part B: Multinomial Logistic Regression
│   ├── part_b_knn.joblib                 # Part B: K-Nearest Neighbors Classifier (k=1)
│   ├── part_b_kmeans.joblib              # Part B: K-Means Clustering (5 clusters, unsupervised)
│   ├── part_c_tfidf.joblib               # Part C: TfidfVectorizer (3,000 max features)
│   ├── part_c_logistic_regression.joblib # Part C: Logistic Regression (C=100)
│   └── part_c_linear_svm.joblib          # Part C: Linear Support Vector Machine (C=1)
├── gui/
│   ├── app.py                            # Streamlit main entry point with sidebar & health checks
│   ├── common.py                         # Path resolution & project helper utilities
│   ├── tab_a.py                          # Part A GUI module (Regression)
│   ├── tab_b.py                          # Part B GUI module (Image Classification & Clustering)
│   └── tab_c.py                          # Part C GUI module (Text Classification)
├── Part A/
│   ├── Part_A_Numerical.ipynb            # End-to-end notebook for Part A
│   ├── insurance.csv                     # Raw Medical Insurance dataset (1,338 rows)
│   └── models/                           # Part A standalone models
├── Part B/
│   ├── Part_B_Images.ipynb               # End-to-end notebook for Part B
│   ├── fruits_subset/                    # Fruits-360 subset (3,280 images across 5 classes)
│   └── models/                           # Part B standalone models
└── Part C/
    ├── Part_C_Text.ipynb                 # End-to-end notebook for Part C
    ├── Spam_CSV/
    │   └── SMSSpamCollection             # Raw UCI SMS Spam Collection dataset (5,572 rows)
    └── models/                           # Part C standalone models
```

---

## 🔬 Modality Summaries

### Part A: Medical Insurance Cost Prediction (Regression)
- **Dataset:** `insurance.csv` (1,338 samples, continuous target `charges`).
- **Features:** Numeric (`age`, `bmi`, `children`) + Categorical (`sex`, `smoker`, `region`).
- **Pipeline:** Fitted `ColumnTransformer` (StandardScaler on numeric, OneHotEncoder on categorical) $\to$ 9 input dimensions.
- **Models:** Linear Regression vs KNN Regressor ($k=3$).
- **Test Performance:** $R^2 \approx 0.84$, $\text{MAE} \approx \$2,700$, $\text{RMSE} \approx \$4,800$.

### Part B: Fruit Recognition & Clustering (Computer Vision)
- **Dataset:** Fruits-360 subset (3,280 images, 5 visually similar red fruits: `Apple Red 1`, `Cherry 1`, `Pomegranate 1`, `Strawberry 1`, `Tomato Cherry Red 1`).
- **Pipeline:** Resize to $64\times 64$ RGB $\to$ Normalize $[0, 1]$ $\to$ 1,764 HOG shape features + 48 HSV color histogram features ($1,812$ total) $\to$ StandardScaler $\to$ PCA (322 components, 95% variance).
- **Models:**
  - **Logistic Regression (Supervised):** Softmax probabilities, 100% test accuracy.
  - **KNN (Supervised, $k=1$):** Nearest neighbor classification, 100% test accuracy.
  - **K-Means (Unsupervised):** 5 clusters, silhouette score evaluated, majority cluster-to-label alignment (~80% accuracy).

### Part C: SMS Spam Detection (Natural Language Processing)
- **Dataset:** Official UCI SMS Spam Collection (5,572 messages $\to$ 5,169 after 403 duplicates dropped; 87.4% ham, 12.6% spam).
- **Pipeline:** HTML unescape $\to$ Lowercase $\to$ Punctuation & number removal $\to$ English stopwords removal $\to$ TF-IDF Vectorizer ($3,000$ features).
- **Models:**
  - **Logistic Regression ($C=100$):** Test Accuracy = 97.68%, Spam Precision = 94.44%, Spam Recall = 86.73%, Spam F1 = 0.9043.
  - **Linear SVM ($C=1$):** Test Accuracy = 97.94%, Spam Precision = 96.67%, Spam Recall = 86.73%, Spam F1 = 0.9140.

---

## 🎓 Professor Demonstration Walkthrough

During your presentation or university defense, follow this step-by-step walkthrough:

1. **Launch the app:** `streamlit run app.py`.
2. **Show the Sidebar Status:** Point out the green indicators showing all 12 pre-trained artifacts loaded from disk with zero data leakage and no retraining during demonstration.
3. **Tab 1 (Part A):**
   - Click the preset button **"Young Non-Smoker (Low Risk)"** $\to$ click Calculate. Show that both models predict low charges (~$2k).
   - Click the preset button **"Older Smoker (High Risk)"** $\to$ click Calculate. Show that charges spike to ~$38k+, explaining that `smoker` has the largest positive linear coefficient in the regression model.
   - Open the "Preprocessing Inspection" expander to show the 9 scaled and one-hot encoded features.
4. **Tab 2 (Part B):**
   - Click the sample button **"🍎 Apple Red 1"** (or upload any fruit image) $\to$ click Classify.
   - Show how both supervised models (Logistic Regression & KNN) agree with 99%+ confidence.
   - Contrast supervised predictions with the **K-Means (Unsupervised)** cluster card: explain that K-Means grouped the image into its geometric cluster without ever seeing ground truth labels during training.
   - Open the technical expander to explain how $1,812$ raw features (HOG shape + HSV color) are compressed into $322$ PCA components while preserving $95\%$ of information.
5. **Tab 3 (Part C):**
   - Click **"🎁 Winner Prize (Spam)"** $\to$ Classify. Both models flag it as SPAM (LR confidence > 99%).
   - Click **"🥗 Lunch Meet (Ham)"** $\to$ Classify. Both models flag it as HAM.
   - Open the "Feature Breakdown" expander to show the table of individual words (`prize`, `claim`, `win`) pushing the probability toward spam vs ham.
6. **Tab 4 (Overview):**
   - Show the summary comparison table and the academic integrity checklist confirming 70/15/15 stratified splits, zero test data leakage, and fixed random seeds.
