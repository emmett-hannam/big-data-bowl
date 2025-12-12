# NFL Big Data Bowl 2026 — Predicting Receiver Targeting & Player Movement

A machine-learning project on NFL player-tracking data for the **Big Data Bowl 2026** Kaggle competition.
Using positional tracking (player x/y, speed, orientation, acceleration) plus play context, the models predict
**which offensive player gets targeted on a passing play** and **where players move** (next-position / direction).
Group project for UVA's **DS 6021** (Fall 2025).

> 🗓️ Sep–Dec 2025 · 🐍 Python (pandas, scikit-learn) + Streamlit/Dash/Flask dashboards
>
> 📦 *Archival/portfolio import (2026). Commit dates backdated to the original work.*
> ⚠️ **Data not included:** the Big Data Bowl tracking dataset is ~2.8 GB and is **not committed** — only
> code, notebooks, figures, and small result tables. Grab the raw data from the
> [Kaggle competition](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/data).

## Approach

- **Primary model — receiver targeting:** a logistic-regression classifier (`target_model.py`) over engineered
  per-receiver features: final-frame geometry, route shape (dx/dy/length), distance to ball-landing, nearest-
  defender separation & angle, QB-relative distance/orientation, and alignment role (slot/outside/inline-TE/
  backfield). Preprocessing via scikit-learn `Pipeline` + `ColumnTransformer` (scaling, one-hot, imputation).
  Evaluated by per-play top-1 accuracy and mean probability on the true target.
- **Player movement / direction:** Elastic-Net linear regression predicting next-frame position
  (`app_functions.py`, `linear_regression.ipynb`).
- **Exploration:** PCA + KMeans clustering, KNN, and UMAP/t-SNE projections (`pcakmeans.ipynb`, `knn.ipynb`)
  to find structure in the player-movement feature space.
- **Apps:** interactive dashboards in Streamlit (`streamlitapp.py`), Dash (`app.py`), and Flask (`server.py`).

## Layout

```
target_model.py          primary logistic-regression targeting model + feature engineering
data_loader.py / data_cleaning.py   data ingestion & cleaning
app_functions.py         Elastic-Net position/direction regression helpers
LOGREG/NEW/              training-CSV builder + top-1 logreg trainer (+ coefficients)
analysis/               feature-importance discovery (numeric + categorical)
*.ipynb                 EDA, linear regression, clustering, KNN, model comparison
streamlitapp.py / app.py / server.py   interactive dashboards
outputs/                small metrics summaries
*.png                   EDA, PCA, KMeans, t-SNE, UMAP figures
requirements.txt        dependencies
```

## Run

```bash
pip install -r requirements.txt
# download the Kaggle data into a local train/ dir (see Kaggle link above), then:
python target_model.py
streamlit run streamlitapp.py
```

## Team (DS 6021, Fall 2025)

A group project; contributions by area:
- **Emmett** — logistic-regression targeting model (`target_model.py`)
- **Jeff** — PCA / K-means / PCR, plus t-SNE & UMAP hyperparameter tuning, and EDA
- **Jarrett** — linear regression and the dashboard

*The heavy tracking data and the original `.git` history are excluded from this portfolio import; the code,
notebooks, and figures tell the full story.*
