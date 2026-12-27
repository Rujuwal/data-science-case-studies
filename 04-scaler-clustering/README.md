# 4. Scaler: learner profiling with clustering

**Goal:** group Scaler learners by company, job position and experience, first with manual peer-group rules and then with unsupervised clustering, and turn the groups into advice for the business.

**Data:** 205,843 records of learners at 37,299 anonymised companies; 174,348 records (149,720 learners) after cleaning. CTC is assumed to be annual pay in INR.

## Approach
1. Cleaning (job-position normalisation in `src/mapping.csv`, outlier handling), years of experience derived as 2021 minus start year, KNN imputation.
2. **Manual clustering:** each learner flagged against pay quartiles of peers in the same company (Tier), company and job position (Class), and company, position and experience (Designation); top companies and positions ranked.
3. **Unsupervised clustering:** standardised features, K-means with k chosen by elbow and silhouette, Ward hierarchical clustering for comparison, cluster profiling and a Hopkins statistic to test for structure.

## Results
- Median CTC rises from 7 lakh (0-2 years) to 15 lakh (10 years) and 26 lakh (20 years); leadership and architect roles earn about 2.5x a software developer.
- Tier 1 learners have a median CTC of 22.0 lakh against 6.7 lakh for Tier 3.
- **K-means (k = 5) and Ward clustering agree on five segments:** juniors at very large employers, small-company lower pay, stale-record mid-career, well paid at high-paying firms, and senior high earners. The structure is real (Hopkins 0.67 versus 0.49 for structure-free data) but overlapping (silhouette 0.24).

| | | |
|---|---|---|
| ![elbow](images/elbow.png) | ![centroids](images/centroids.png) | ![K-means vs hierarchical](images/km_vs_hc.png) |

Full write-up: [report/Scaler_Clustering_RujuwalGarg.pdf](report/Scaler_Clustering_RujuwalGarg.pdf)

## How to run
Place the learner file as `data.csv` (provided with the Scaler case study) in `src/`, then from `src/`:
```bash
python prep.py      # cleaning and feature preparation
python manual.py    # manual clustering flags and top-N tables
python cluster.py   # K-means and hierarchical clustering
python build_pdf.py
```
