# 8. FlipItNews: news article classification with NLP

**Goal:** sort news articles into five categories (Politics, Technology, Sports, Business, Entertainment) from their text, and compare at least three classifiers.

**Data:** 2,225 articles with a category and the full text (no missing values). 99 rows are exact duplicates, so 2,126 articles are unique. Sports 511, Business 510, Politics 417, Technology 401, Entertainment 386.

## Approach
1. Explore the data: shape, articles per category, article length, duplicates.
2. A user-defined `process_text` function: remove non-letters and lower-case, tokenise, remove stop words, lemmatise. One article is shown before and after each step.
3. Label-encode the target; a `vectorize` function lets the user choose **Bag of Words** or **TF-IDF** (fitted on the training texts only, `min_df=2`, 10,751 features).
4. 75:25 stratified split (1,668 train / 557 test).
5. **Naive Bayes** baseline with confusion matrix and classification report, then one `train_evaluate` function for Decision Tree, Nearest Neighbors (cosine) and Random Forest, each on both feature sets.
6. Checks: 5-fold cross-validation, a small grid search per model, a learning curve, and the same comparison after removing duplicate articles.

## Results (test set, 557 articles)
| Model | Accuracy: Bag of Words | Accuracy: TF-IDF | Macro F1: TF-IDF | Tuned test accuracy |
|---|---|---|---|---|
| **Naive Bayes** | **98.2%** | **97.3%** | 0.972 | 97.7% |
| Random Forest | 96.6% | 96.2% | 0.962 | 96.9% |
| Nearest Neighbors | 93.7% | 95.5% | 0.954 | 96.4% |
| Decision Tree | 85.5% | 84.2% | 0.839 | 84.2% |

- Naive Bayes is the best of the three models the brief names, and the cheapest to train (about 2 ms against 1 s for the forest). It reaches 94% with only 166 training articles.
- The top three are within a couple of points; one test article is 0.18 points, and the 95% margin is about +/- 1.4 points. After removing duplicate articles Nearest Neighbors (97.7%) edged ahead of Naive Bayes (96.2%) on TF-IDF, so I do not claim a big win.
- Bag of Words against TF-IDF is mixed: better for Naive Bayes, Random Forest and Decision Tree, worse for Nearest Neighbors.
- 41 of the 557 test articles also appear in the training set because of the duplicates; the report shows the effect.
- Mistakes are mostly Entertainment read as Politics and Technology read as Business.

| | | |
|---|---|---|
| ![top words](images/top_words.png) | ![model comparison](images/compare.png) | ![confusion matrices](images/confusion.png) |

Full write-up and the questionnaire answers: [report/FlipItNews_NLP_RujuwalGarg.pdf](report/FlipItNews_NLP_RujuwalGarg.pdf)

## Data source
- **File:** `flipitnews-data.csv` (5 MB) from Scaler's case-study link: https://drive.google.com/file/d/1I3-pQFzbSufhpMrUKAROBLGULXcWiB9u/view
- The data is not redistributed in this repo.

## Notes
- NLTK's stop-word list and WordNet need a separate download. To keep the code runnable with `pip install` alone, this version uses scikit-learn's English stop-word list, NLTK's tokenizer and the `lemminflect` lemmatizer (its dictionary is inside the package). Swapping in NLTK's own list and `WordNetLemmatizer` is a small change in `process_text` and may move a few numbers slightly.

## How to run
Place `flipitnews-data.csv` in `src/` (about 3 minutes on two CPU cores). From `src/`:
```bash
python flip_nlp.py    # explore, process text, encode, vectorise, train and compare models, make charts
python build_pdf.py   # build the report
```
