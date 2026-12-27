# 5. Zee: movie recommender systems

**Goal:** build and compare recommenders from past ratings so a streaming service can suggest movies viewers are likely to enjoy.

**Data:** MovieLens 1M (GroupLens): 1,000,209 ratings from 6,040 users on 3,706 rated movies (3,883 in the catalogue); the user-movie matrix is 95.5% empty.

## Approach
1. Read the `::`-separated .dat files, merge ratings, users and movies, derive release year and decade, EDA.
2. **Item-based Pearson** recommender on a movie-by-user pivot table (NaN filled with 0), top-5 similar movies for any title.
3. **Cosine similarity**: item-item and user-user matrices, scipy CSR sparse matrix, scikit-learn `NearestNeighbors` (cosine, brute force), and an adjusted-cosine variant.
4. **Matrix factorization** with cmfrec (ALS) and Surprise (SVD), d = 4, random 80/20 split, regularisation tuned on a validation set.
5. Similarity from the MF embeddings, a d = 2 embedding plot compared with PCA and t-SNE, and a user-based Pearson recommender for a new user.
6. A genre-overlap benchmark over 400 movies to compare the similarity methods independently.

## Results
- **Matrix factorization (d = 4): RMSE 0.864, MAPE 26.1%** (cmfrec); Surprise SVD RMSE 0.875, MAPE 26.6%. Global mean 1.120, user and item bias only 0.911.
- Top 3 movies similar to *Liar Liar*: Mrs. Doubtfire, Dumb & Dumber, Ace Ventura: Pet Detective.
- 96% of cosine neighbours share a genre with the query movie (random picks: 36%), although genres were never used by the model.
- The d = 4 embeddings are good for predicting ratings but weaker than plain cosine for finding similar movies (54% genre match).

| | | |
|---|---|---|
| ![embeddings d=2](images/emb_labelled.png) | ![neighbour quality](images/bench.png) | ![MF comparison](images/mf_compare.png) |

Full write-up: [report/Zee_RecommenderSystems_RujuwalGarg.pdf](report/Zee_RecommenderSystems_RujuwalGarg.pdf)

## Data source
- **Dataset:** MovieLens 1M from GroupLens Research, University of Minnesota.
- **Download:** [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip) (about 6 MB; dataset page: https://grouplens.org/datasets/movielens/1m/).
- **Scaler's copy:** the case study ships the same three files as `zee-ratings.dat`, `zee-users.dat` and `zee-movies.dat` (with a header line added) in a [Google Drive folder](https://drive.google.com/drive/folders/1qe3di-dDXC4uMZp8dGIv-J_bFHoKjrWi). Either source works; the scripts detect the header line.
- **Citation:** F. Maxwell Harper and Joseph A. Konstan, "The MovieLens Datasets: History and Context", ACM Transactions on Interactive Intelligent Systems 5(4), 2015.
- The data is not redistributed in this repo.

## How to run
Unzip the data and place `ratings.dat`, `users.dat` and `movies.dat` in `src/` (rename the Scaler copy by dropping the `zee-` prefix). From `src/`:
```bash
python prep_eda.py    # parse, merge, EDA and figures
python models.py      # recommenders, MF, embeddings, new-user method
python build_pdf.py
```
