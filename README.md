# Video Game Sales Prediction Models Analysis

An interactive Flask web application and model analysis dashboard that forecasts regional (**North America, Europe, Japan, Other**) and **Global** video game sales from release metadata (**Year, Platform, Genre, Publisher**) across **8 machine learning models**.

Built to run with a lightweight **NumPy-only inference engine** (no `scikit-learn` or `PyTorch` required at runtime), making it fast to run locally and small enough to deploy directly as a serverless Python app on Vercel.

---

## Pages & Features

- **Product Page (`/`)** — Retro-styled sales forecaster (*Game Sales Forecaster 2000*):
  - Enter a game's release year, platform, genre, and publisher (or search any of the 16,598 real games) to compare regional and worldwide sales predictions across all 8 models.
  - Browseable **Game Library** (top sellers, random test-set samples, or title search) showing predicted vs. actual sales and a detail modal per game.
  - **Model Hall of Fame** ranking models by test-set log-scale R².
- **Analysis Dashboard (`/analysis`)** — Interactive evaluation workbench:
  - **Overview** — Pipeline summary, dataset stats, and feature-group permutation importance.
  - **Predict** — Single-game predictor with per-region and log-scale breakdowns across every model.
  - **Multivariate vs. Per-region** — Direct comparison of multi-output OLS vs. 4 independent per-region linear models vs. direct Global regression.
  - **Models** — Full test-set metrics, 5-fold cross-validation breakdown, tree tuning results, and MLP 16-configuration grid search.
  - **Batch test** — Sample up to 500 games from the train/test/full split and compute live MAE, median AE, bias, and per-model win counts.
  - **Charts** — 26 pre-rendered EDA, preprocessing, tuning, and evaluation plots with a full-screen lightbox viewer.

> `/product` automatically redirects to `/`.

---

## Dataset & Modeling

- **Source:** Video Game Sales dataset (Kaggle) — **16,598 games** with >100,000 copies sold (`13,278` train / `3,320` test).
- **Features (60 total):**
  - `Year` (`1980–2020`, median `2007`)
  - One-hot encoded `Platform` (`31` platforms), `Genre` (`12` genres), and `Publisher_Top` (top `15` publishers + `Other`, covering `578` total publishers).
- **Formulas:**
  ```text
  target            ỹ = ln(1 + y)
  back to millions  ŷ = max(0, e^(ŷ_log) - 1)
  Global            Ĝ = ŷ_NA + ŷ_EU + ŷ_JP + ŷ_Other
  MLP inputs only   x' = (x - μ) / σ   (StandardScaler fitted on the training set)
  ```

### Test-Set Model Performance (`n = 3,320`)

| Model | Mean Region R² (log) | Global R² (log) | Global MAE (M) | Best Region (JP R² log) |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest (tuned)** (`max_features=0.33`, `min_samples_leaf=5`) | **0.247** | **0.258** | 0.485 | **0.407** |
| **Neural Network (tuned MLP)** (`60→256→128→4`, dropout `0.1`, lr `0.001`) | 0.247 | 0.257 | **0.476** | 0.399 |
| **Neural Network (baseline MLP)** (`60→128→64→4`, dropout `0.2`, lr `0.005`) | 0.215 | 0.234 | 0.499 | 0.375 |
| **Linear Regression (multivariate)** | 0.206 | 0.211 | 0.499 | 0.361 |
| **Linear Regression (per-region ×4)** | 0.206 | 0.211 | 0.499 | 0.361 |
| **Decision Tree (tuned)** (`min_samples_leaf=20`) | 0.200 | 0.204 | 0.499 | 0.345 |
| **Random Forest (default)** (`100` trees) | 0.118 | 0.118 | 0.517 | 0.329 |
| **Decision Tree (default)** | -0.090 | -0.085 | 0.576 | 0.186 |
| *Linear Regression (direct Global, reference)* | — | *0.217* | *0.486* | — |

---

## Lightweight NumPy Inference

Vercel Python serverless functions have a **250 MB** size limit, which PyTorch alone exceeds. To keep deployments small and fast without sacrificing accuracy, all trained scikit-learn and PyTorch models are exported via [`tools/export_vercel_bundle.py`](tools/export_vercel_bundle.py) into compressed NumPy arrays (`web/bundle/models.npz`, ~23 MB) and evaluated in [`web/predictor.py`](web/predictor.py):

- **Linear Regression** — matrix multiplication (`X @ W.T + b`)
- **Decision Trees & Random Forests** — vectorized traversal over concatenated flat node arrays
- **MLPs** — training-set standardization followed by float32 `[Linear → ReLU] × n → Linear` layers

Predictions match the original scikit-learn models identically and match PyTorch within float32 rounding (`< 1e-6` in log space) across all 16,598 games.

---

## Project Structure

```text
├── api/
│   └── index.py                     # Vercel WSGI entrypoint (exposes Flask `app`)
├── tools/
│   └── export_vercel_bundle.py      # Exports trained sklearn/PyTorch models -> web/bundle/ (not deployed)
├── web/
│   ├── app.py                       # Flask routes & JSON API
│   ├── predictor.py                 # NumPy-only inference engine
│   ├── bundle/
│   │   ├── models.npz               # Exported weights & tree arrays (~23 MB)
│   │   ├── preprocess.json          # Feature schema & one-hot categories
│   │   ├── metrics.json             # Test, CV, tuning & feature-importance metrics
│   │   ├── nn_config.json           # MLP architecture & hyperparameters
│   │   └── vgsales_processed.csv    # Processed dataset (16,598 games)
│   ├── templates/
│   │   ├── product.html             # Product page (/)
│   │   └── index.html               # Analysis dashboard (/analysis)
│   └── static/
│       ├── css/                     # Stylesheets (product.css, style.css)
│       ├── js/                      # Frontend logic (product.js, app.js)
│       └── plots/                   # 26 pre-rendered analysis charts (.png)
├── requirements.txt                 # Runtime deps: flask, numpy, pandas
├── vercel.json                      # Bundles web/** and sets maxDuration=30s
├── .python-version                  # Python 3.12
└── .vercelignore                    # Excludes tools/, .venv/, __pycache__/
```

---

## API Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Product page |
| `GET /analysis` | Analysis dashboard |
| `GET /api/meta` | Regions, platforms, genres, publishers, model descriptions, metrics, and NN config |
| `POST /api/predict` | Forecast sales for `{ year, platform, genre, publisher, game_id? }` across all models |
| `GET /api/search?q=<query>` | Case-insensitive game title search |
| `GET /api/random?split=test\|train\|all` | Fetch a random game record |
| `GET /api/library?mode=top\|random\|search&n=24` | Games with actual sales and predictions from every model |
| `GET /api/batch?n=25&split=test\|train\|all` | Batch evaluation with MAE, median AE, bias, and model win counts |

---

## Run Locally

### Windows (PowerShell / Command Prompt)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python web\app.py
```

### macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python web/app.py
```

Then open:
- Product page: <http://127.0.0.1:5000/>
- Analysis dashboard: <http://127.0.0.1:5000/analysis>

Optional CLI flags: `--open` opens `/` automatically in your browser (`--open --analysis` opens `/analysis`).

---

## Deploy on Vercel

1. Push the repository to GitHub and import it on [vercel.com](https://vercel.com) (**Add New → Project**).
2. Vercel automatically detects the **Flask** framework preset, installs dependencies from `requirements.txt` using Python 3.12 (`.python-version`), and routes all paths to `api/index.py`.
3. `vercel.json` ensures `web/**` (model bundle, templates, static assets) is packaged with the serverless function and sets `maxDuration` to `30s`.
4. Leave Build Command and Output Directory empty, then deploy.

Or deploy directly with the Vercel CLI:

```bash
npm i -g vercel
vercel --prod
```

> **Note:** The first request after a cold start takes a few seconds while the serverless function loads pandas and the 23 MB model bundle.

---

## Rebuilding the Model Bundle

If you retrain the models in an environment with `scikit-learn`, `joblib`, and `torch` installed and have the trained artifacts in `models/` and `data/`:

```bash
python tools/export_vercel_bundle.py
```

This regenerates `web/bundle/models.npz`, `preprocess.json`, `nn_config.json`, `metrics.json`, and `vgsales_processed.csv`.
