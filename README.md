# Fashion Recommender

A two-stage recommender for the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset: 31M real purchases from 1.4M customers. Given a customer's history, it predicts the 12 items they're most likely to buy next week.

**Stack:** Python 3.12 · Polars · LightGBM · Optuna · FastAPI · SQLite · Docker · pytest · uv

**Demo:** a video of the demo page (each customer's 12 picks, with the reason for each, next to their recent purchases) is available on request. It isn't embedded here because the product photos belong to H&M, and the dataset is licensed for non-commercial competition use only, so this repo doesn't redistribute them. To run the demo yourself, download the data with your own Kaggle account and follow [Setup](#setup).

## Approach

1. **Baselines:** trending items, and each customer's own recent purchases. The real model has to beat these.
2. **Candidate generation:** about 83 plausible items per customer from four sources (repurchases, other colors of bought products, items bought together, trending by age).
3. **Ranking:** a LightGBM LambdaRank model reorders the candidates using 47 customer, item and customer-item features.
4. **Serving:** a batch job precomputes every customer's picks; a FastAPI app in Docker looks them up.
5. **v2:** CLIP image embeddings for visual similarity.

**Evaluation:** a strictly time-based split. Train on everything before the final week, predict that week, and score with MAP@12 (the competition metric) plus Recall@12. A random split would leak future purchases into training.

## Setup

```bash
uv sync                                # installs Python 3.12 + dependencies
uv run fashion-recommender download    # tabular files only (~3.5 GB), needs a Kaggle token
uv run fashion-recommender prepare     # CSV -> compact Parquet
uv run fashion-recommender evaluate    # score the baselines on the held-out week
uv run fashion-recommender candidates  # candidate recall per source + ranking ceiling
uv run fashion-recommender rank        # train the ranker, score the held-out week (~3 min)
uv run fashion-recommender tune        # Optuna search; resumable, writes configs/ranker_params.json
uv run fashion-recommender batch       # precompute every customer's 12 picks into SQLite (~20 min)
uv run fashion-recommender images      # thumbnails for the 200 demo customers (downloads the ~29 GB archive once)
docker compose up                      # demo page + API at http://localhost:8000
uv run pytest
```

> On Windows-on-ARM, the x64 build of Polars needs `POLARS_SKIP_CPU_CHECK=1`. Importing `fashion_recommender` sets it automatically. In a notebook, import the package before Polars.

## Results

| Model | MAP@12 | Recall@12 |
|---|---|---|
| Popular (last 7 days) | 0.00875 | 0.0229 |
| Repurchase + popular | 0.02628 | 0.0409 |

1. The model works. It beats the strongest simple rule (re-recommend what you bought, then best-sellers) by 35% on MAP and catches 42% more purchases.
2. The ranker uses its candidates reasonably well. Only 12.7% of purchases are anywhere in the ~83 candidates. Of those reachable purchases, the ranker gets 46% (5.79 ÷ 12.7) into its top 12.
3. Candidates are the bottleneck. 87% of what people bought never reaches the ranker, so no model can recommend it. That's why a perfect ranker would only reach 0.146, and why better candidate sources (such as CLIP image similarity) are the next lever.
4. Small differences are noise. Rerunning the same model scores up to about 0.0004 differently, so tuning's ±0.0002 changes mean "no real difference."

Validation week: 2020-09-16 → 2020-09-22, with 68,984 customers who made a purchase. Training data: 31.5M purchases before that week.

## Stage 1: candidate generation

Four sources, each built strictly from data before the cutoff (a test rewrites all future rows and checks that candidates don't change). Validation week: 68,984 customers, 213,728 purchases to find.

| Source | Avg per customer | Recall alone | Cumulative recall | Time |
|---|---|---|---|---|
| Repurchase (last 26 weeks) | 11.8 | 3.1% | 3.1% | 0.1s |
| Same product, other colors | 10.8 | 2.3% | 4.9% | 0.2s |
| Bought together (P(B\|A), same-day baskets) | 17.6 | 3.4% | 6.2% | 0.4s |
| Trending by age bucket | 50.0 | 7.3% | 12.7% | 0.2s |
| ~~ALS collaborative filtering~~ (removed) | 14.3 | 1.5% | 13.1% | 42.6s |

**Ceiling:** a perfect ranker over these ~83 candidates would score MAP@12 = **0.146**, against a best baseline of 0.026.

Quotas were set by measurement: an even ×2 scale-up reaches 14.9% recall, but most of the gain comes from the cheap sources, so they got the extra room. **ALS was tried and removed.** It was about 400× slower than the other sources combined and added only 0.5 points of candidate recall. In the ranker it made no difference: an ablation without its candidates and features scored MAP@12 0.03511 vs 0.03508. Removing it cut a full training run from 709s to 187s.

## Stage 2: LightGBM LambdaRank ranker

Trained on 4 prior weeks (Aug 19 – Sep 15). Each week generates candidates at the week's start, computes 47 features from data before it, and labels which candidates were bought. All positives are kept, plus 20% of negatives (1.6M training rows). The model is evaluated on every candidate (5.7M rows) for the held-out week. A full run takes about 3 minutes.

| Model | MAP@12 | Recall@12 |
|---|---|---|
| Popular (last 7 days) | 0.00875 | 2.29% |
| Repurchase + popular | 0.02628 | 4.09% |
| **LightGBM ranker** | **0.03547** | **5.79%** |
| *Ceiling (perfect ranker over these candidates)* | *0.14609* | |

- The ranker beats the strongest baseline by **35%** (MAP@12 0.0263 → 0.0355).
- **Noise floor:** essentially the same model scored 0.03511 and 0.03547 in two runs, because random negative sampling picks different training rows. Differences smaller than about 0.0005 shouldn't be read as real improvements.
- **Top features by gain:** department (16.0%), days since the customer bought this item (10.2%), repurchase score (8.8%), yesterday's sales (6.4%), days since the customer last shopped (5.7%). Recency and momentum dominate, which fits a trend-driven fashion business.
- Validation here is the final week of the released data, not Kaggle's hidden test week, so these numbers show progress against our own baselines and aren't directly comparable to leaderboard scores.

## Hyperparameter tuning: a null result

A 40-trial Optuna search (TPE sampler, median pruning after the first fold) over 12 settings: learning rate, trees, leaves, regularization, row/column sampling, LambdaRank truncation, categorical smoothing, negative sampling rate, and whether to use categoricals at all.

**Protocol:** tuning never sees the validation week. Each trial trains on 4 weeks and scores two earlier weeks (Sep 2 and Sep 9); the score is their mean MAP@12. The default settings ran as trial 0 for reference. The single best trial was then retrained and scored on the validation week **once**.

| Settings | Tuning weeks (mean MAP@12) | Validation MAP@12 | Recall@12 |
|---|---|---|---|
| Default (300 trees, 63 leaves) | 0.03369 | 0.03547 | 5.79% |
| Tuned (150 trees, 196 leaves) | 0.03389 | 0.03531 | 5.81% |

- **No measurable accuracy gain.** The tuned settings gained +0.0002 on the tuning weeks and lost 0.0002 on validation, both within the ~0.0005 noise floor. Once the sampler had learned the space, all 22 completed trials from trial 11 on scored between 0.03360 and 0.03389, a spread no bigger than the noise: very different settings all score about the same, so the ranker has plateaued.
- **The tuned settings are kept anyway, for speed.** They match the default's accuracy with half the trees, which roughly halves scoring time. `rank` loads them from `configs/ranker_params.json` (delete the file to go back to the defaults).
- **What mattered most** (Optuna importance): number of trees (23%, fewer was better), categorical group size (17%), column sampling (17%), LambdaRank truncation level (11%).
- **Where the headroom is:** candidates, not the model. Only 12.7% of real purchases reach the candidate list, and a perfect ranker over today's candidates would score 0.146, four times the current model. Better candidate sources and features are the next lever.
- **Engineering notes:** the study is stored in SQLite and resumes after an interruption (unfinished trials are marked failed, the sampler seed is offset so a resumed run doesn't repeat trials). `tune` keeps Windows awake for the whole run: the first attempt lost 6 hours to Modern Standby.

## Serving: precomputed recommendations

The model doesn't run at request time. It's the usual pattern for this kind of recommender: a batch job does all the heavy work, and the website only does an indexed lookup.

```
transactions ──► batch job (Polars + LightGBM, ~20 min) ──► recommendations.db (SQLite) ──► FastAPI in Docker ──► page / JSON
```

**Batch job** (`fashion-recommender batch`):
1. Retrains the ranker with the tuned settings on the 4 most recent weeks, so it has seen everything up to the end of the data (Sep 22, 2020).
2. Ranks every customer active in the last 26 weeks (744,034 customers, about 83 candidates each) in chunks of 100k to bound memory. Each chunk takes about 2.5 minutes, 20 minutes in all. A test checks that chunking doesn't change the results.
3. Gives the other 628k customers (lapsed or never bought) their age group's trending list. Their only candidates would be that same list, so ranking them would cost half the compute for nothing.
4. Writes one SQLite file (785 MB: 8.9M ranked picks, recent purchases, catalog text). It's built under a temporary name and renamed when complete, so the API never reads a half-written file.

Each pick keeps the candidate source that best explains it, and the page shows it: "You've bought this before," "Another colour of something you bought," "Often bought with your recent purchases," "Trending in your age group." Of the 8.9M picks, 64% come from trending, 14% are repurchases, 13% other colours, and 10% bought-together.

**API** (`src/fashion_recommender/api.py`):

| Endpoint | Returns |
|---|---|
| `GET /api/customers/{id}/recommendations` | 12 picks with product details and reason (404 for an unknown id) |
| `GET /customers/{id}` | demo page: the picks next to the customer's recent purchases |
| `GET /customers/random` | a random demo customer |
| `GET /health` | which week is being served and when it was built (503 if the database is missing) |
| `GET /docs` | interactive OpenAPI docs |

- **Latency:** 24 ms median and 41 ms p95 over 300 random customers, through Docker Desktop's port forwarding on a laptop.
- **Read-only:** the database is opened in SQLite's read-only mode and mounted read-only into the container.
- **Small image (275 MB):** it installs only the `serve` dependency group (FastAPI, Uvicorn, Jinja2) from `uv.lock` with hashes, with no Polars or LightGBM, and runs as a non-root user with a health check.
- **Data stays local:** the database and photos are mounted at runtime, never baked into the image or committed. The H&M data is licensed for non-commercial competition use, so the demo runs locally and isn't hosted publicly. Only the photos the 200 demo customers' pages can show (about 2,300) are pulled from the archive and shrunk to thumbnails. Per-file API downloads were tried first, but Kaggle's per-file quota ran out after about 300 photos, and it then answered "404 not found" for photos that exist. So the archive is downloaded once and kept for the CLIP work.
