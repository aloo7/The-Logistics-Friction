# The Logistics Friction

[![ci](https://github.com/aloo7/The-Logistics-Friction/actions/workflows/ci.yml/badge.svg)](https://github.com/aloo7/The-Logistics-Friction/actions/workflows/ci.yml)

Predicting which Olist e-commerce orders will arrive late: a five-person team project, forked from the team repo [hiten4/The-Logistics-Friction](https://github.com/hiten4/The-Logistics-Friction). My part (Ayush Tiwary) was the demo stack, merged upstream as [PR #1](https://github.com/hiten4/The-Logistics-Friction/pull/1).

## Why it matters

In the team's processed Olist data, 7.7% of rows are orders delivered after their estimated delivery date (`is_delayed`). If an order can be flagged as at risk when it is placed, an operations team can warn the customer or prioritise the shipment before the delay becomes a complaint.

Every metric in this README comes from a command in this repository, shown next to it. The README also reports a problem in the team's evaluation: duplicate rows land on both sides of the train/test split, which makes the tree-model scores optimistic.

## Architecture

The team built the data pipeline and the model experiments. I built the demo stack around the team's simplest model, a 7-feature logistic regression.

```mermaid
flowchart TB
    subgraph TEAM["Built by the team"]
        RAW["Olist raw tables<br/>data/raw/*.rar<br/>Aditi Garg"]
        PREP["Cleaning, EDA, features<br/>src/ and .py files/<br/>Aditi Garg, hiten4"]
        DATA["Processed datasets<br/>data/processed/*.zip<br/>hiten4, divyaitiz"]
        EXP["LR, RF, XGBoost,<br/>LightGBM, comparison<br/>.py files/, Shanmuk"]
        RAW --> PREP --> DATA --> EXP
    end
    subgraph DEMO["Built by Ayush Tiwary"]
        TRAIN["train_baseline_model.py<br/>retrains team's 7-input<br/>logistic regression<br/>saves artifacts/*.joblib"]
        CONTRACT["model_contract.py<br/>feature contract"]
        API["api.py, FastAPI<br/>/health, /predict"]
        UI["streamlit_app.py<br/>scenarios, risk bands"]
        TRAIN --> CONTRACT --> API --> UI
    end
    EXP ~~~ TRAIN
```

Cleaning (`src/DataEngineering.py`) and feature engineering (`src/feature_engineering.py`) are separate scripts that each read the raw CSVs; they are not wired into one command. The demo trainer reads `data/processed/final_poc_dataset.zip`. A request flows: Streamlit form, `POST /predict`, pydantic validation, `model_contract.predict_delay()`, cached sklearn pipeline, risk band from `demo_config.py`, JSON back to Streamlit.

## Results

Two separate things are measured here, on two different processed datasets. Do not compare the tables with each other.

### (a) Demo model: the one the API serves

The model design is the team's 7-feature baseline. My part was making it reproducible, saving it and serving it.

| Held-out 20% split (22,527 of 112,635 rows) | Value |
|---|---|
| ROC-AUC | 0.5780 |
| PR-AUC | 0.1023 |
| Base rate (share delayed) | 7.7% |
| Delayed class at threshold 0.5 | precision 0.09, recall 0.54 |

```bash
python train_baseline_model.py
```

This is a weak baseline, barely above chance: ROC-AUC 0.578 where 0.5 is random, and PR-AUC 0.102 against a 7.7% base rate (about 1.3 times random). The demo was scoped to the team's existing baseline to keep changes small ([design spec](docs/superpowers/specs/2026-04-17-demo-baseline-design.md)); it shows a working prediction service, not a useful predictor. The script overwrites `artifacts/baseline_logreg_pipeline.joblib`; `git checkout -- artifacts/` restores the committed file.

### (b) Team model comparison, and the leakage finding

Shanmuk's comparison, 75 features (`settings.FEATURES` plus state and category dummies) on `final_dataset.zip`, stratified random 80/20 split, seed 42. Rerun here with the command below:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression | 0.7098 | 0.1689 |
| Random forest | 0.7402 | 0.2009 |
| XGBoost (best by PR-AUC) | 0.7585 | 0.2397 |
| LightGBM | 0.7575 | 0.2336 |

Logistic regression, XGBoost and LightGBM match the team's original README (commit `78fbfdb`) to four decimals. Random forest was reported as 0.7404 / 0.2021; the small drift is likely library versions, since `requirements.txt` is unpinned.

```bash
python -m zipfile -e data/processed/final_dataset.zip .   # writes final_dataset.csv (git-ignored)
python ".py files/model_comparison.py"                   # under a minute on 2 CPU cores
```

Run both from the repository root: the script reads `final_dataset.csv` from the current folder and writes two PNG plots there (not git-ignored). It also calls `plt.show()`; on a desktop, close the plot windows or set `MPLBACKEND=Agg`.

**Leakage.** `src/feature_engineering.py` joins `order_items` onto orders, so an order with several items becomes several rows, and repeated units of the same product typically give identical rows. The experiment scripts then split rows at random, so copies of one order land in both train and test. `scripts/leakage_check.py` measures this with the same split, then again after `drop_duplicates()`. "Test rows also in train" counts test rows whose feature vector is identical to a training row.

| Measure | Team split | Deduplicated |
|---|---|---|
| Rows | 112,063 | 101,432 |
| Exact duplicate rows | 10,631 (9.5%) | 0 |
| Test rows also in train | 3,050 of 22,413 (13.6%) | 0 of 20,287 |
| Test base rate | 7.7% | 7.8% |
| XGBoost ROC-AUC | 0.7585 | 0.7273 |
| XGBoost PR-AUC | 0.2397 | 0.2026 |

Deduplicating also shrinks the test set, so the drop above mixes two effects. The cleaner comparison keeps the team's model and split and scores the same predictions separately on the test rows that have an identical twin in training and on those that do not:

| Same model, team split | Test rows with a twin in train | Test rows without one |
|---|---|---|
| Rows | 3,050 | 19,363 |
| Base rate | 6.8% | 7.9% |
| XGBoost ROC-AUC | 0.9241 | 0.7285 |
| XGBoost PR-AUC | 0.5652 | 0.2054 |

On rows it has effectively seen, the model looks excellent; on the rest it scores almost exactly what the deduplicated run gives. Both methods put the honest estimate near ROC-AUC 0.73 and PR-AUC 0.20, not 0.76 and 0.24.

10,564 of the 10,631 duplicate rows come from orders with 2 or more items. The XGBoost configuration is copied from `model_comparison.py`, so its first column reproduces the table above. Deduplicating does not remove all leakage: items of one order with different products still share order-level features across the split. A split grouped by order (or by purchase date) needs the raw tables, because the processed CSV has no order id or timestamp column.

```bash
python scripts/leakage_check.py   # under a minute on 2 CPU cores; writes results/leakage_check.json
```

## Quick start

Tested with Python 3.11 on Linux.

```bash
git clone https://github.com/aloo7/The-Logistics-Friction.git
cd The-Logistics-Friction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest
```

Run the API, then the app in a second terminal (with the venv active):

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

```bash
python -m streamlit run streamlit_app.py   # opens http://localhost:8501
```

Set `LOGISTICS_BACKEND_URL` if the API runs somewhere other than `http://127.0.0.1:8000`. To call the API directly:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' \
  -d '{"approval_delay":3,"estimated_delivery_time":7,"purchase_day_of_week":5,"purchase_hour":20,"total_items":1,"total_price":30,"total_freight_value":45}'
```

That request returns `"predicted_class":"Delayed"`, `"delay_probability":0.7449...` and `"risk_band":"High"`.

<details>
<summary>Request fields and risk bands</summary>

| Field | Meaning | Accepted |
|---|---|---|
| `approval_delay` | Days from purchase to order approval | >= 0 |
| `estimated_delivery_time` | Days from purchase to estimated delivery | > 0 |
| `purchase_day_of_week` | 0 = Monday through 6 = Sunday | 0 to 6 |
| `purchase_hour` | Hour of purchase, 24-hour clock | 0 to 23 |
| `total_items` | Items in the order | > 0 |
| `total_price` | Item price before freight | >= 0 |
| `total_freight_value` | Freight amount | >= 0 |

The API returns 422 for a missing field or an out-of-range value and ignores unknown fields. `predicted_class` uses a 0.5 threshold. Risk bands (`demo_config.py`): Low below 0.40, Medium below 0.65, High otherwise. The Streamlit app has five preset scenarios that span all three bands.

</details>

## How it's verified

- **Tests.** `pytest` runs 6 tests: `/health` and `/predict` response shapes, a 422 for `purchase_hour=30`, dataset columns, rejection of a payload with missing features, and probability bounds. They cover the demo stack only; they do not check metrics, the risk-band thresholds or the Streamlit UI.
- **CI.** [`.github/workflows/ci.yml`](.github/workflows/ci.yml), Python 3.11 on ubuntu-24.04. Job 1 installs `requirements.txt`, runs `pytest -q`, retrains the demo model in a throwaway copy of the repo, and fails unless it prints ROC-AUC 0.5780 and PR-AUC 0.1023. Job 2 runs the leakage script and compares it with the committed [`results/leakage_check.json`](results/leakage_check.json) (counts exact, AUCs within 0.005).
- **Leakage script.** [`scripts/leakage_check.py`](scripts/leakage_check.py) reads `data/processed/final_dataset.zip` directly and imports the team's feature list from `.py files/settings.py`, so it needs no setup beyond `requirements.txt`.

## Team and credit

This was a team checkpoint project. Git history is the only record of who did what; commit counts are from `git shortlog -sn d37e706` (this fork's `main` before this README was written), so the later README and CI commits are not counted. Aditi and Shanmuk each committed under two git identities, combined here.

- **[hiten4](https://github.com/hiten4)**, 5 commits. Owner of the team repo. Feature-engineering pipeline (`src/feature_engineering.py`) and the final processed dataset (`final_dataset.zip`). Reorganised the upstream repo after PR #1.
- **Aditi Garg** ([aditi23garg](https://github.com/aditi23garg)), 11 commits. Raw Olist tables, data cleaning (`src/DataEngineering.py`), EDA scripts and notebook, `.gitignore`, the first `requirements.txt`.
- **[divyaitiz](https://github.com/divyaitiz)**, 12 commits. Original README, HLD and LLD design docs, the processed POC dataset (`final_poc_dataset.zip`), the overview spreadsheet, the repo layout, and the final deck (upstream only).
- **Shanmuk** ([ShanmukYadav](https://github.com/ShanmukYadav)), 6 commits. Logistic-regression baseline, random forest, XGBoost, LightGBM, the model comparison and threshold table, `settings.py`, the modelling section of the original README.
- **Ayush Tiwary** ([aloo7](https://github.com/aloo7)), 8 commits. The demo stack: trainer, saved model, feature contract, FastAPI service, Streamlit app, tests.

Upstream repository: [hiten4/The-Logistics-Friction](https://github.com/hiten4/The-Logistics-Friction). My work arrived there as [PR #1](https://github.com/hiten4/The-Logistics-Friction/pull/1).

## My contribution

My part, merged into the team repo as PR #1: I turned the team's logistic-regression baseline into a runnable demo, with a reproducible training script and saved model, a shared feature-contract module, a FastAPI prediction service, a Streamlit app with preset scenarios and risk bands, and 6 pytest tests. Teammates built the data cleaning, feature engineering, EDA and the tree-model comparison.

My eight commits:

- [`6d9946e`](https://github.com/aloo7/The-Logistics-Friction/commit/6d9946e) design spec for a minimal demo around the existing 7-feature baseline.
- [`1b9d3e0`](https://github.com/aloo7/The-Logistics-Friction/commit/1b9d3e0) `train_baseline_model.py` and `model_contract.py`: trainer that reads the committed zip, feature contract, cached loader, `predict_delay()`.
- [`776161a`](https://github.com/aloo7/The-Logistics-Friction/commit/776161a) the trained artifact.
- [`db941d3`](https://github.com/aloo7/The-Logistics-Friction/commit/db941d3) first Streamlit app.
- [`7b18f03`](https://github.com/aloo7/The-Logistics-Friction/commit/7b18f03) validate the model artifact on startup.
- [`8e2a21b`](https://github.com/aloo7/The-Logistics-Friction/commit/8e2a21b) README for the demo flow.
- [`cd6d810`](https://github.com/aloo7/The-Logistics-Friction/commit/cd6d810) adds `docs/FRONTEND_ENGINEERING_REPORT.md` (the commit title does not describe the change).
- [`d37e706`](https://github.com/aloo7/The-Logistics-Friction/commit/d37e706) `api.py`, `demo_config.py` and the 6 tests; Streamlit rewritten to call the API.

`train_baseline_model.py` reproduces Shanmuk's `logistic_regression_baseline.py` (same features, split, seed and pipeline); I did not design the model. `docs/FRONTEND_ENGINEERING_REPORT.md` lists `requirements.txt` as created by me; history shows Aditi Garg and Shanmuk created it and my commits changed it.

I used AI coding agents for this work: the design spec sits in `docs/superpowers/`, a coding-agent plugin's folder layout, and PR #1 is titled "[codex] add backend audit fixes for demo stack". This README, the leakage script and the CI workflow were also written with a coding agent.

## Limitations

- **Experiment scripts have hardcoded paths.** `logistic_regression_baseline.py` reads a hardcoded Windows path. The other model scripts read `final_dataset.csv` from the current folder, and editing `DATA_PATH` in `settings.py` has no effect because each script reads the CSV before importing settings. Extracting the zip at the repo root and running from there works; that was checked for `model_comparison.py` only.
- **The saved model is an unpinned scikit-learn pickle.** It was pickled with scikit-learn 1.8.0 and `requirements.txt` allows `>=1.3,<2`, so a fresh install (1.9.1 today) loads it with `InconsistentVersionWarning`. Retrain it, or pin scikit-learn 1.8.0, if that matters.
- **Probabilities are not calibrated.** The logistic regression uses `class_weight="balanced"`, which pushes scores up for a 7.7% class: the "Routine order" scenario shows a 29% delay probability. No calibration or cost analysis backs the 0.40 and 0.65 band cut-offs in `demo_config.py`, and the five scenarios were chosen to give visibly different bands (`docs/FRONTEND_ENGINEERING_REPORT.md`, section 7).
- **Random row split.** The demo and every experiment split rows at random, with no grouped or time-based split, which is how the duplicate rows above leak. `docs/LLD.md` recommends a time-based split; it was not built.
- **Threshold tuning picks the lowest threshold.** `model_comparison.py` chooses the threshold that maximises recall, so it always returns the lowest value tried, 0.10: recall 0.9902 at precision 0.0828, close to flagging every order.
- **Do not sync this fork with upstream.** After PR #1, upstream moved `api.py`, `model_contract.py`, `demo_config.py`, `streamlit_app.py` and `train_baseline_model.py` into `.py files/` and `requirements.txt` into `docs/`. There the data and artifact paths no longer resolve and the tests fail to collect. This fork's `main` is the last working version of the demo.
- **Smaller gaps.** The folder `.py files/` keeps its upstream name, so quote it in commands. The raw tables are RAR archives that need an external `unrar`. `docs/HLD.md` and `docs/LLD.md` describe parts that were never built (a `saved_model.pkl`, batch prediction).

## Data

The [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) on Kaggle. This repo ships the nine raw tables as RAR archives in `data/raw/` and two processed CSVs zipped in `data/processed/`:

- `final_poc_dataset.zip`: 112,635 rows, 56 columns. Used by the demo trainer and the tests.
- `final_dataset.zip`: 112,063 rows, 76 columns. Used by the team experiments and the leakage script.

The dataset has its own license, set by its publisher. Check the Kaggle page before reusing or redistributing the data; this README does not state a license because none was verified for it.

## License

None. There is no license file in this fork or in the upstream repository, so the code remains the copyright of its authors. Adding a license needs agreement from all five contributors.
