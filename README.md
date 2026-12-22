# Tata Play Subscriber Retention & Support Copilot

## At a glance

- **Type:** Academic capstone using synthetic subscriber data.
- **Workflow:** ETL and SQLite → churn modelling → segmentation and revenue-at-risk → policy-assisted support.
- **Run:** Install dependencies, run `python generate_data.py`, then `python -m src.main` from the repository root.
- **Verify:** `python -m unittest discover -s tests -v`.
- **Scope:** The support copilot uses a deterministic mock LLM; optional vector retrieval is not required for the fallback workflow.


An IIT Patna certification capstone demonstrating a small, reproducible Python workflow for subscriber data preparation, churn prediction, customer segmentation, revenue-at-risk estimation, and policy-assisted support.

The project uses synthetic data and an offline mock LLM. It is an academic prototype, not a production customer-support system.

## Project scope

| Part | Area | What it does |
|---|---|---|
| A | Data foundation | Inspects and cleans CSV data, creates a SQLite database, and runs business queries. |
| B | Churn prediction | Builds leakage-aware features and compares Logistic Regression and Random Forest classifiers. |
| C | Segmentation and retention | Applies K-means clustering, profiles subscriber groups, predicts next-cycle recharge amounts, and estimates revenue at risk. |
| D | Support copilot | Classifies tickets, extracts structured fields, evaluates policy-grounded answers, and generates retention briefs. |

## Repository structure

```text
.
├── data/
│   ├── raw/                 # Generated source datasets
│   ├── clean/               # Cleaned datasets
│   ├── policies/            # Policy text used by the support copilot
│   └── tataplay.db          # SQLite database created by Part A
├── outputs/                 # Models, scores, evaluations, and reports
├── src/
│   ├── part_a.py
│   ├── part_b.py
│   ├── part_c.py
│   ├── part_d.py
│   └── main.py
├── sql/
│   └── queries.sql
├── tests/
├── generate_data.py
├── mock_llm.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.12 recommended
- Git
- pip
- Packages listed in `requirements.txt`

Use a virtual environment so project dependencies remain isolated.

## Setup and execution

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python generate_data.py
python -m src.main
```

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python generate_data.py
python -m src.main
```

Run commands from the repository root. The main script executes Parts A–D in order and returns a non-zero exit status if a part fails.

To run one part independently:

```bash
python -m src.part_a
python -m src.part_b
python -m src.part_c
python -m src.part_d
```

Run Parts A, B, and C before Part D because Part D consumes the full-population churn scores produced by Part C.

## Part A — Data foundation

Part A:

- Inspects subscriber, recharge, and plan data, and imports ticket records into SQLite.
- Removes duplicate or empty subscriber identifiers.
- Normalizes city, age, payment-mode, auto-renew, and recharge-status values.
- Writes cleaned subscriber and recharge CSV files.
- Creates a SQLite database containing subscribers, recharges, and tickets.
- Creates the business-analysis views used by the SQL queries.

Invalid age and payment-mode values are written as blanks so downstream preprocessing can treat them as missing values. SQLite insertion failures stop the database build rather than being silently ignored.

**Recharge referential-integrity note (verified dataset):** The cleaned database contains 2,400 subscriber rows and 12,995 distinct recharge rows. Ten recharge rows reference subscriber IDs `TP09000`–`TP09009`, which are absent from the cleaned subscriber table. These rows remain in the recharge table. Q4 starts from the subscriber table and uses a `LEFT JOIN`, so it includes subscribers with zero linked recharges but excludes those 10 orphan recharge rows from its numerator. The verified Q4 result is 2,400 subscribers, 12,985 linked recharges, and an average of 5.41 recharges per subscriber. This is a finding about the generated dataset; the query was left unchanged because it measures recharges associated with the cleaned subscriber population.

Key outputs:

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`
- `data/tataplay.db`

## Part B — Churn prediction

Part B builds subscriber-level features using the observation window from 1 October 2025 through 31 March 2026.

It compares Logistic Regression and Random Forest models. Preprocessing is included in scikit-learn pipelines, model selection uses validation data, and the classification threshold is selected without using the held-out test set.

Key outputs:

- `outputs/churn_model.joblib`
- `outputs/label_encoders.joblib`
- `outputs/test_scores.csv`

The test-score file is a held-out evaluation artifact. It is not a complete list of subscriber scores; Part C combines these scores with model predictions for the remaining subscribers before producing its full-population retention output.

## Part C — Segmentation and revenue at risk

Part C:

- Scales tenure, viewing hours, and monthly recharge features for K-means.
- Selects the cluster count using silhouette scores.
- Profiles the resulting subscriber segments.
- Predicts next-cycle recharge amount using Ridge regression.
- Estimates revenue at risk from churn probability and predicted next-cycle recharge.

The regression target is `next_cycle_recharge_inr`; current `monthly_recharge_inr` is an input feature. Only records with an observed next-cycle target are used to train the regression model. A held-out split produces MAE and R² metrics before the final scoring model is refit on all eligible records.

For subscribers who have already churned, the predicted next-cycle recharge is a counterfactual estimate. It is not observed revenue.

Key outputs:

- `outputs/segments.csv`
- `outputs/retention_priority.csv`
- `outputs/next_recharge_model_metrics.json`
- `outputs/kmeans_model.joblib`
- `outputs/scaler.joblib`
- `outputs/ridge_model.joblib`
- `outputs/ridge_scaler.joblib`
- `outputs/ridge_imputation_values.joblib`

`retention_priority.csv` contains a churn probability for each subscriber and is the source used by Part D to choose retention-brief candidates. The observed churn label is not used to select those candidates.

## Part D — Support copilot

Part D demonstrates four support workflows:

1. **Ticket classification:** assign a ticket to `billing`, `signal`, `plan_change`, or `cancellation`.
2. **Structured extraction:** extract subscriber ID, category, urgency, and refund intent.
3. **Policy evaluation:** check answerable and unanswerable questions against the supplied policy text.
4. **Retention briefs:** generate concise actions with a policy source reference for the 15 subscribers with the highest model-predicted churn probabilities.

Unrecognized classifications and invalid extraction responses are preserved as explicit errors instead of being silently converted to a billing result. The mock client also retries rate-limit responses and extraction validation failures.

Key outputs include:

- `outputs/ticket_classifications.json`
- `outputs/rag_evaluation.json`
- `outputs/retention_briefs.json`

The project uses a deterministic local mock LLM. It does not make live model calls or represent a production LLM integration. The policy evaluation is a small synthetic test set and should not be interpreted as a general measure of real-world RAG quality.

**Retrieval fallback note:** Part D attempts ChromaDB retrieval and can optionally load the `all-MiniLM-L6-v2` model through `sentence-transformers`. When ChromaDB is unavailable, vector search is inactive and the mock policy-answer path falls back to lexical sentence matching over the context supplied with the request, using query-term overlap with inverse-document-frequency-style weighting. If `sentence-transformers` is unavailable, the optional MiniLM model is not loaded. A successful run with these warnings verifies the fallback workflow, not the ChromaDB/MiniLM vector-retrieval path or its ranking quality.

## SQL queries

The SQL file contains queries and views for subscriber churn, revenue, recharge activity, retention groups, and ticket-category distribution. Part A creates the SQLite tables required by these queries, including the ticket table.

To inspect the database manually:

```bash
python -c "import sqlite3; c=sqlite3.connect('data/tataplay.db'); print(c.execute('SELECT name, type FROM sqlite_master WHERE type IN (''table'',''view'') ORDER BY type, name').fetchall()); c.close()"
```

## Verification

Run the lightweight regression checks from the repository root:

```bash
python -m unittest discover -s tests -v
```

These tests use Python's standard `unittest` framework and do not require pytest.

**Local verification record (6 December 2026; Python 3.12.7):** the latest reported local run passed all 7 regression tests, and `python -m src.main` completed Parts A–D. That run emitted optional-dependency warnings because ChromaDB and `sentence-transformers` were unavailable; the retrieval limitation and fallback behavior are documented above. This is a local verification record, not a CI result.

After running the pipeline, check that:

- The main command completes successfully.
- The subscriber and recharge clean files are created.
- The SQLite database contains the expected tables and views.
- Part B produces held-out test scores.
- Part C produces a probability and retention-priority row for every subscriber.
- The regression metrics file reports held-out MAE and R².
- Part D records classification and extraction failures explicitly.
- Retention briefs are selected by predicted risk, not by the observed churn label.

If a required input or model output is missing, the relevant part should stop with an error rather than silently inventing a substitute.

## Limitations

- All subscriber, recharge, ticket, and policy examples are synthetic.
- The mock LLM is deterministic and does not behave like a general-purpose language model.
- The policy evaluation dataset is small. Answerable questions are tested with their expected policy document supplied as context, so this measures grounded answer matching rather than end-to-end retrieval ranking.
- Churn and recharge predictions depend on the generated data and modelling assumptions.
- Clusters describe patterns in this dataset; they do not prove causal customer behaviour.
- This project is an academic demonstration, not a deployed Tata Play service.

## Repository

[GitHub: Muneer148/tata-play-retention-support-copilot](https://github.com/Muneer148/tata-play-retention-support-copilot)
