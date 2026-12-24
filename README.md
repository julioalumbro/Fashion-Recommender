# Fashion Recommender

A two-stage recommender for the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset: 31M real purchases from 1.4M customers. Given a customer's history, it predicts the 12 items they're most likely to buy next week.

**Stack:** Python 3.12 · Polars · LightGBM · implicit (ALS) · pytest · uv

## Approach

1. **Baselines:** trending items, and each customer's own recent purchases. The real model has to beat these.
2. **Candidate generation** *(next)*: about 100 plausible items per customer from repurchases, trending items, items often bought together, and collaborative filtering.
3. **Ranking** *(next)*: a LightGBM ranker scores candidates using customer, item and customer-item features.
4. **v2:** CLIP image embeddings for visual similarity.

**Evaluation:** a strictly time-based split. Train on everything before the final week, predict that week, and score with MAP@12 (the competition metric) plus Recall@12. A random split would leak future purchases into training.

## Setup

```bash
uv sync                                # installs Python 3.12 + dependencies
uv run fashion-recommender download    # tabular files only (~3.5 GB), needs a Kaggle token
uv run fashion-recommender prepare     # CSV -> compact Parquet
uv run fashion-recommender evaluate    # score models on the held-out week
uv run pytest
```

> On Windows-on-ARM, the x64 build of Polars needs `POLARS_SKIP_CPU_CHECK=1`. Importing `fashion_recommender` sets it automatically. In a notebook, import the package before Polars.

## Results

| Model | MAP@12 | Recall@12 |
|---|---|---|
| Popular (last 7 days) | 0.00875 | 0.0229 |
| Repurchase + popular | 0.02628 | 0.0409 |

Validation week: 2020-09-16 → 2020-09-22, with 68,984 customers who made a purchase. Training data: 31.5M purchases before that week.
