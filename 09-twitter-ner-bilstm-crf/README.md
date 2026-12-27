# 9. Twitter: named entity recognition on tweets (BiLSTM + CRF, BERT pipeline)

**Goal:** tag the people, places, companies, facilities, products, music artists, movies, sports teams, TV shows and other things in tweets without relying on hashtags.

**Data:** WNUT-16 tweets in CoNLL format: 2,394 training tweets (1,496 entities) and 3,850 test tweets (3,473 entities), 10 entity types, 21 BIO tags. The test set has many more unseen names than the training set (about half of the tokens inside test entities never occur in training).

## Approach
1. Read the CoNLL files, check structure, tag and token statistics (mentions, hashtags, URLs, class imbalance, train/test shift).
2. Normalise tokens (URL, @mention, number, hashtag), train a TensorFlow `Tokenizer`, pad to 40, keep a casing/token-shape feature, 85:15 train/validation split of the training file.
3. **BiLSTM + CRF** with a CRF layer written from scratch in TensorFlow (TF-Addons is not available for current Python/TensorFlow), Viterbi decoding, early stopping on validation entity F1.
4. Embeddings: random, word2vec trained on the training tweets, and pretrained Twitter vectors (gensim `glove-twitter-100`, word2vec file format) over a 100,000-word vocabulary, frozen.
5. 20 controlled runs: bidirectional vs one direction, CRF vs softmax, embedding source, frozen vs trainable, casing features, units, dropout, learning rate, batch size, layers, word dropout, early stopping on/off.
6. Entity-level precision / recall / F1 (seqeval), per-type scores, error analysis (seen vs unseen names), predictions on my own sentences.
7. `src/ner_bert.py`: BERT (`bert-base-uncased`) token-classification pipeline with sub-token label alignment, three hyperparameter settings, early stopping and `save_pretrained`. **Not run in this version**: the model weights come from huggingface.co, which was blocked where I worked, so the report contains no BERT numbers.

## Results (official test set, entity-level)
| Model | Precision | Recall | F1 |
|---|---|---|---|
| BiLSTM-CRF, random embeddings | 0.245 | 0.135 | 0.174 |
| BiLSTM-CRF, word2vec trained on the training tweets | 0.175 | 0.189 | 0.181 |
| **BiLSTM-CRF, Twitter vectors (frozen, 100k vocabulary) + casing features, lr 0.005 (selected on validation F1)** | **0.489** | **0.340** | **0.401** |

- The CRF layer helped (F1 0.130 without it, 0.174 with it, random embeddings); wide-coverage pretrained vectors helped most (0.174 to 0.347), casing features added about 5 points.
- Early stopping gave a small gain over training all 60 epochs (test F1 0.401 vs 0.394) with 19 fewer epochs.
- Recall is the weak side: the model finds 77% of entities whose name it saw in training but only 28% of new names. Weakest types: musicartist, tvshow, movie, product, other.
- Each run used one seed and the validation set is small, so differences of about 0.02 F1 between hyperparameter runs are noise.

![eda](images/eda.png)
![experiments](images/lstm_experiments.png)
![per type](images/lstm_per_type.png)

Full write-up and the questionnaire answers: [report/Twitter_NER_RujuwalGarg.pdf](report/Twitter_NER_RujuwalGarg.pdf)

## Data source
- **Files:** `wnut 16.txt.conll` (training, 0.4 MB) and `wnut 16test.txt.conll` (test, 0.6 MB) in Scaler's Drive folder: https://drive.google.com/drive/folders/14IgdWzzpjp166rhNhp9UFenjUp_czaGo
- Save them as `train.conll` and `test.conll` in `src/`. The data is not redistributed in this repo.
- Pretrained vectors: `gensim.downloader.load("glove-twitter-100")` (downloads 387 MB). The scripts read them from `~/gensim-data/glove-twitter-100/`.

## How to run
About 1 hour on two CPU cores for the LSTM experiments (BERT adds roughly another hour and needs access to huggingface.co). Uses `tf_keras` (the Keras 2 API, as in TensorFlow 2.15). From `src/`:
```bash
python ner_eda.py          # structure, statistics, figures
python ner_lstm.py         # embeddings, bidirectional vs one direction, CRF vs softmax, hyperparameters, early stopping
python ner_lstm_report.py  # test scores per type, error analysis, own sentences, figures
python ner_bert.py         # BERT fine-tuning (needs bert-base-uncased from huggingface.co)
python build_pdf.py
```
