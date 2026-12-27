# Data Science Case Studies

Nine end-to-end business case studies completed during the Scaler data science programme. Each one goes from raw data to a business recommendation: cleaning, exploratory analysis, modelling, evaluation and a written report (PDF).

**Author:** Rujuwal Garg - Data Analyst and AI Engineer

## Projects

| # | Project | Problem type | Techniques | Headline result | Report |
|---|---------|--------------|------------|-----------------|--------|
| 1 | [Jamboree: graduate admission chances](01-jamboree-linear-regression) | Regression | OLS, VIF, residual diagnostics, Ridge and Lasso | Test R² 0.816, MAE 0.043 | [PDF](01-jamboree-linear-regression/report/Jamboree_LinearRegression_RujuwalGarg.pdf) |
| 2 | [LoanTap: loan default](02-loantap-logistic-regression) | Binary classification | Logistic regression, feature engineering, precision-recall and threshold analysis | ROC AUC 0.707 on 396k loans; cut-off 0.21 catches 60% of defaulters | [PDF](02-loantap-logistic-regression/report/LoanTap_LogisticRegression_RujuwalGarg.pdf) |
| 3 | [Ola: driver attrition](03-ola-ensemble-learning) | Binary classification | KNN imputation, SMOTE-NC, Random Forest, Gradient Boosting, XGBoost | Test ROC AUC 0.907 (Gradient Boosting) | [PDF](03-ola-ensemble-learning/report/OLA_EnsembleLearning_RujuwalGarg.pdf) |
| 4 | [Scaler: learner clustering](04-scaler-clustering) | Unsupervised learning | Manual peer-group flags, K-means, hierarchical (Ward) clustering | 5 learner segments from 174k records | [PDF](04-scaler-clustering/report/Scaler_Clustering_RujuwalGarg.pdf) |
| 5 | [Zee: movie recommender systems](05-zee-recommender-systems) | Recommendation | Item and user collaborative filtering, cosine KNN on CSR, matrix factorization (cmfrec, Surprise) | MF RMSE 0.864, MAPE 26.1% | [PDF](05-zee-recommender-systems/report/Zee_RecommenderSystems_RujuwalGarg.pdf) |
| 6 | [AdEase: Wikipedia page-view forecasting](06-adease-time-series) | Time series forecasting | ADF/KPSS, STL decomposition, ACF/PACF, ARIMA, SARIMA, SARIMAX with a campaign flag, Prophet, rolling-window evaluation | English SARIMAX MAPE 5.7% (4.4% on Dec 2016 holdout); campaign days about 20% busier | [PDF](06-adease-time-series/report/AdEase_TimeSeries_RujuwalGarg.pdf) |
| 7 | [Porter: delivery time estimation](07-porter-neural-network-regression) | Regression, neural networks | Datetime features, outlier removal (IQR), random forest, Keras MLP with ten tuned configurations | NN test RMSE 0.33 min (random forest 2.14, linear 2.68) | [PDF](07-porter-neural-network-regression/report/Porter_NeuralNetworkRegression_RujuwalGarg.pdf) |
| 8 | [FlipItNews: news article classification](08-flipitnews-nlp-text-classification) | Text classification (NLP) | Text cleaning and lemmatisation, Bag of Words and TF-IDF, Naive Bayes, Decision Tree, Nearest Neighbors, Random Forest, cross-validation, grid search | Naive Bayes 97.3% accuracy (TF-IDF), 98.2% (Bag of Words) on 557 test articles | [PDF](08-flipitnews-nlp-text-classification/report/FlipItNews_NLP_RujuwalGarg.pdf) |
| 9 | [Twitter: named entity recognition](09-twitter-ner-bilstm-crf) | Sequence labelling (NLP) | CoNLL BIO data, word2vec-format Twitter embeddings, BiLSTM with a hand-written CRF layer, hyperparameter and early-stopping study, error analysis; BERT pipeline included but not run | BiLSTM-CRF entity F1 0.40 on 3,850 test tweets (precision 0.49, recall 0.34) | [PDF](09-twitter-ner-bilstm-crf/report/Twitter_NER_RujuwalGarg.pdf) |

## Skills shown

- **Data preparation:** cleaning, date parsing, aggregation to entity level, missing-value imputation (including KNN), outlier treatment, feature engineering.
- **Modelling:** linear and logistic regression, bagging and boosting, clustering, collaborative filtering, matrix factorization, time series (ARIMA, SARIMA, SARIMAX, Prophet), neural network regression (Keras), text classification (Bag of Words, TF-IDF, Naive Bayes), sequence labelling (BiLSTM-CRF).
- **Evaluation:** train/test discipline, cross-validation, rolling-origin evaluation for time series, class imbalance (SMOTE-NC applied inside the folds), leakage checks, ROC and PR curves, threshold selection, RMSE and MAPE, precision/recall/F1 and confusion matrices, duplicate-leakage checks.
- **Communication:** every project ends with insights, recommendations and limits written for a business reader.
- **Tools:** Python, pandas, NumPy, scikit-learn, statsmodels, XGBoost, imbalanced-learn, cmfrec, Surprise, Prophet, TensorFlow / Keras, NLTK, lemminflect, gensim, seqeval, SciPy sparse matrices, matplotlib, seaborn, reportlab.

## Data sources

| # | Dataset | Where to get it |
|---|---------|-----------------|
| 1 | Jamboree admissions (500 rows) | [Direct CSV link](https://d2beiqkhq929f0.cloudfront.net/public_assets/assets/000/001/839/original/Jamboree_Admission.csv) from the Scaler case study |
| 2 | LoanTap loans (396,030 rows) | Scaler case-study platform (no public link) |
| 3 | Ola driver records (19,104 rows) | Scaler case-study platform (no public link) |
| 4 | Scaler learner records, hashed (205,843 rows) | [Scaler's Drive folder](https://drive.google.com/drive/folders/12E3CmKig9QVJ5N2Hh60_T6yTnj-XTuZk) |
| 5 | MovieLens 1M (1,000,209 ratings) | [GroupLens](https://grouplens.org/datasets/movielens/1m/), direct file [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip) |
| 6 | Wikipedia web traffic, 145,063 pages x 550 days (`train_1.csv`, 278 MB) and an English campaign flag | [Scaler's Drive folder](https://drive.google.com/drive/folders/1mdgQscjqnCtdg7LGItomyK0abN6lcHBb) |
| 7 | Porter deliveries, 175,777 orders (`data_2.csv`, 15.7 MB) | [Scaler's Drive file](https://drive.google.com/file/d/1kkgBGldeswHBgVKEJiqqG7VZvqZNMc-5/view) |
| 8 | FlipItNews articles, 2,225 rows (`flipitnews-data.csv`, 5 MB) | [Scaler's Drive file](https://drive.google.com/file/d/1I3-pQFzbSufhpMrUKAROBLGULXcWiB9u/view) |
| 9 | WNUT-16 tweets in CoNLL format, 2,394 train and 3,850 test tweets (`wnut 16.txt.conll`, `wnut 16test.txt.conll`) | [Scaler's Drive folder](https://drive.google.com/drive/folders/14IgdWzzpjp166rhNhp9UFenjUp_czaGo) |

Each project README has the exact file name and the folder to place it in.

## Repository layout

```
NN-project-name/
  README.md     problem, approach, results, how to run
  report/       the full PDF report
  images/       selected charts used in the README
  src/          analysis scripts and report builder
```

## Running the code

```bash
pip install -r requirements.txt
```

Raw datasets are **not** included in this repository (the case-study data is provided by Scaler, and the MovieLens data by GroupLens). The table above and each project README say where to get them and which files to place next to the scripts. Run the scripts from inside that project's `src/` folder, in the order given in the project README.
