
# Tata Play Subscriber Retention & Support Copilot

## Overview

An AI and Machine Learning capstone project designed to
identify subscribers at risk of churn, estimate revenue at
risk, segment customers, and assist support agents through
an intelligent retention and support copilot.

The project uses synthetic subscriber, recharge, support
ticket, and policy data representing a fictional Tata Play
business scenario.

### Project Components

- Part A: Data Foundation
- Part B: Churn Prediction You Can Trust
- Part C: Segments, Spend Model and Revenue at Risk
- Part D: Support Copilot


### Technology Stack

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.12.10 | Core programming language |
| Pandas | 3.1.2 | Data cleaning and analysis |
| NumPy | 2.5.5 | Numerical computations |
| SQLite | 3.49.1 | Database storage and SQL queries |
| Scikit-learn | 1.9.1 | Machine learning and preprocessing |
| Joblib | 1.6.0 | Model persistence |
| Pydantic | 2.14.4 | Structured output validation |
| LangChain Core | 1.9.0 | Prompt construction |
| ChromaDB | 1.5.9 | Vector storage and retrieval |
| Sentence Transformers | 6.3.0 | Text embeddings |
| Offline Mock LLM | Supplied script | Offline LLM responses |

### Development Environment

- Operating System: Windows
- IDE: Visual Studio Code
- Terminal: Windows PowerShell
- Virtual Environment: .venv
- Dependency Management: requirements.txt

All installed dependencies are recorded in requirements.txt
to support reproducibility.

All four parts (A, B, C and D) are implemented
and validated. All required output files have
been generated successfully.



## Reproduce

Run the following commands from the project root directory
using Windows PowerShell.

### Prerequisites

- Python 3.12 recommended (verified using Python 3.12.10).
- SQLite 3.25 or later (verified using SQLite 3.49.1).
- Internet access for initial dependency installation and
  the first download of the sentence embedding model.
- No paid API, GPU, or API key is required for mock-mode execution.
- All dependencies are pinned in requirements.txt.

### Execution Steps

1. Create a virtual environment.

   ```powershell
   python -m venv .venv
   ```

2. Activate the virtual environment.

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies.

   ```powershell
   pip install -r requirements.txt
   ```

4. Generate the synthetic datasets.

   ```powershell
   python generate_data.py
   ```

5. Audit the raw datasets.

   ```powershell
   python scripts\audit_raw_data.py
   ```

6. Clean the datasets.

   ```powershell
   python -m src.data_cleaning
   ```

7. Create the SQLite database.

   ```powershell
   python -m src.database
   ```

8. Execute the SQL queries.

   ```powershell
   python -m src.run_sql_queries
   ```

9. Build the churn modelling features.

   `python -m src.features`

10. Create stratified training, validation and test sets.

    `python -m src.data_split`

11. Verify the preprocessing pipeline.

    `python -m src.preprocessing`

12. Demonstrate the impact of data leakage.

    `python -m src.leakage_experiment`

13. Train baseline models and evaluate decision tree depth.

    `python -m src.churn_model`

14. Perform hyperparameter tuning.

    `python -m src.model_tuning`

15. Select cost-sensitive thresholds and evaluate the test set.

    `python -m src.threshold_selection`

16. Save the selected model and generate test scores.

    `python -m src.model_persistence`

17. Run K-Means clustering experiments.

    ```bash
    python -m src.segmentation
    ```

18. Profile customer segments and generate segment assignments.

    ```bash
    python -m src.segment_profiling
    ```

19. Run correlation analysis and spend prediction models.

    ```bash
    python -m src.spend_model
    ```

20. Run the regression coefficient stability experiment.

    ```bash
    python -m src.coefficient_stability
    ```

21. Generate the revenue-at-risk retention priority list.

    ```bash
    python -m src.revenue_at_risk
    ```

22. Enable offline mock LLM mode and run the reliable
    LLM client demonstrations.

    ```powershell
    $env:LLM_MODE = "mock"
    python -m src.llm_client_demo
    ```

23. Run additional LLM client reliability tests.

    ```bash
    python -m src.llm_client_tests
    ```

24. Run the weak, zero-shot and few-shot ticket classification experiments.

    ```bash
    python -m src.ticket_classifier
    ```

25. Run Pydantic validation demonstrations and structured ticket extraction.

    ```bash
    python -m src.ticket_extractor
    ```
26. Build and validate the policy vector store

```powershell
python -m src.rag_pipeline
```

27. Evaluate semantic retrieval and calibrate the rejection threshold

```powershell
python -m src.rag_evaluation
```

28. Evaluate grounded and ungrounded policy answers

```powershell
python -m src.rag_answer_evaluation
```

29. Compare alternative document chunk sizes

```powershell
python -m src.rag_chunk_experiment
```

30. Run the integrated retention copilot.

    ```powershell
    python -m src.copilot
    ```
### Fresh-Environment Reproducibility Verification

A complete end-to-end reproducibility test was performed on
6 December 2026 using an isolated temporary project copy
and a newly created Python virtual environment.

Previously generated raw data, cleaned data, policy files,
the SQLite database, and output artifacts were removed from
the verification copy before executing the pipeline.

The original project was preserved throughout the test.

#### Environment Verification

| Check | Result |
|---|---|
| Python version | 3.12.10 |
| SQLite version | 3.49.1 |
| Pinned dependency installation | PASS |
| Dependency compatibility | PASS |
| Major library imports | PASS |
| CPU-based execution | PASS |
| Python syntax compilation | PASS |
| LLM execution mode | Mock |

#### End-to-End Execution Results

| Project Section | Scripts Executed | Result |
|---|---:|---|
| Part A — Data Foundation | 5 | PASS |
| Part B — Churn Prediction | 8 | PASS |
| Part C — Segmentation and Revenue at Risk | 5 | PASS |
| Part D — Support Copilot | 9 | PASS |
| Total | 27 | PASS |

#### Required Output Reproducibility

The regenerated output files were compared with the original
output files using SHA-256 checksums.

| Output File | SHA-256 Comparison |
|---|---|
| churn_model.joblib | Identical |
| test_scores.csv | Identical |
| segments.csv | Identical |
| retention_priority.csv | Identical |
| ticket_classification.csv | Identical |
| ticket_extractions.jsonl | Identical |
| rag_eval.csv | Identical |
| retention_briefs.jsonl | Identical |

All eight required output artifacts reproduced exactly.

Additionally, all 14 generated raw data, cleaned data,
and policy files reproduced with identical SHA-256 checksums.

#### Key Reproduced Results

| Metric | Reproduced Value |
|---|---:|
| Clean subscribers | 2,400 |
| Clean recharge records | 12,985 |
| Churn prediction test subscribers | 480 |
| Maximum churn probability difference | 0.0 |
| Selected churn decision threshold | 0.30 |
| Churn test business cost | INR 54,900 |
| Estimated business cost savings | 55.58% |
| Identical segment assignments | 2,400 |
| Actual churners among top 15 | 12 |
| Top-15 revenue at risk | INR 8,716.53 |
| Few-shot classification accuracy | 97.26% |
| Final valid ticket extractions | 146/150 |
| Correct grounded policy answers | 12/12 |
| Correct rejection responses | 4/4 |
| Valid retention briefs | 15/15 |

The test confirmed deterministic reproduction of the required
outputs under the verified dependency versions and mock LLM
configuration.

This verification was performed on the same Windows computer
using a fresh virtual environment. Existing package and
embedding caches may have been reused. Reproducibility across
different operating systems, hardware configurations, library
versions, and live LLM providers has not been established.

---
## Part A

### Data Foundation: Audit, Clean, Store, Query

Part A establishes a reliable data foundation for churn
prediction, customer segmentation, revenue analysis,
and the support copilot.

### A1. Environment Setup and Data Generation

The project uses a Python virtual environment with
dependencies recorded in requirements.txt.

The supplied generate_data.py and mock_llm.py scripts
are retained without modification.

Generated data:

| Dataset | Count |
|---|---:|
| Raw subscribers | 2415 |
| Raw recharges | 13055 |
| Support tickets | 150 |
| Policy files | 5 |

Dependencies were recorded using:

`pip freeze > requirements.txt`

Dependency verification using `pip check` returned:

`No broken requirements found.`

Data generation completed successfully:

`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

### A2. Raw Data Audit

#### Subscribers Dataset

Shape: 2415 rows and 17 columns.

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

#### Subscriber Data Quality Findings

| Metric | Count |
|---|---:|
| Total raw rows | 2415 |
| Exact duplicate rows | 15 |
| Distinct subscriber IDs | 2400 |
| Missing ages | 99 |
| Invalid ages outside 10–100 | 6 |
| Missing payment modes | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto-renew spellings | 6 |
| Missing next-cycle recharge | 516 |

#### Recharges Dataset

Shape: 13055 rows and 6 columns.

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

#### Recharge Data Quality Findings

| Metric | Count |
|---|---:|
| Total raw rows | 13055 |
| Exact duplicate rows | 60 |
| Distinct recharge IDs | 12995 |
| Non-numeric recharge amounts | 366 |
| Distinct raw status spellings | 6 |
| Unmatched subscriber IDs (rows) | 10 |

### A3. Subscriber Data Cleaning

The following cleaning operations were performed:

| Cleaning operation | Records affected |
|---|---:|
| Removed exact duplicate rows | 15 |
| Standardized city names | 892 |
| Standardized auto-renew values | 695 |
| Converted invalid ages to missing | 6 |

City names were trimmed and standardized using
case-insensitive mappings.

| Alternative name | Standardized name |
|---|---|
| Bangalore | Bengaluru |
| Bombay | Mumbai |
| Madras | Chennai |
| Calcutta | Kolkata |
| New Delhi | Delhi |
| Hyd | Hyderabad |

Auto-renew values were standardized to Yes and No.
Age values outside the range 10–100 were converted
to missing values.

#### Clean Subscriber Results

| Metric | Result |
|---|---:|
| Total subscribers | 2400 |
| Missing ages | 104 |
| Missing payment modes | 114 |
| Missing next-cycle recharge | 514 |
| Churned subscribers | 514 |
| Non-churned subscribers | 1886 |
| Churn rate | 21.42% |

#### City Distribution

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

#### Auto-Renew Distribution

| Auto-renew | Subscribers |
|---|---:|
| No | 1355 |
| Yes | 1045 |

No missing subscriber values were imputed in Part A.
Imputation is reserved for the Part B preprocessing
pipeline and will be fitted using training data to
prevent data leakage.

### A4. Recharge Data Cleaning

| Cleaning operation | Records affected |
|---|---:|
| Removed exact duplicates | 60 |
| Removed unmatched subscriber rows | 10 |
| Standardized status values | 5099 |
| Rebuilt invalid recharge amounts | 364 |
| Parsed retained recharge dates | 12985 |

Recharge status values were converted to lowercase.

Recharge amounts were converted to numeric values.
Amounts that could not be converted were reconstructed
using the corresponding subscriber's monthly recharge
amount.

Recharge dates were converted to datetime values.

#### Clean Recharge Results

| Metric | Result |
|---|---:|
| Original rows | 13055 |
| Rows after duplicate removal | 12995 |
| Final cleaned rows | 12985 |
| Missing amounts | 0 |
| Missing dates | 0 |
| Successful recharges | 11442 |
| Failed recharges | 1422 |
| Pending recharges | 121 |
| Total successful revenue (INR) | 6457573 |

The plans dataset was copied without data transformations.
Both raw and cleaned plans contain 6 rows and 5 columns.

#### Clean Data Files

- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv

### A5. SQLite Database and SQL Analysis

The cleaned datasets were stored in data/tataplay.db
using Python sqlite3 and Pandas DataFrame.to_sql().

| Database table | Rows |
|---|---:|
| subscribers | 2400 |
| recharges | 12985 |
| plans | 6 |

All four SQL queries are stored in sql/queries.sql
and executed through src/run_sql_queries.py.

#### Q1. Revenue by Plan

Only successful recharges were considered.
INNER JOIN operations connected recharges, subscribers,
and plans.

| Plan | Revenue (INR) | Average (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.60 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.30 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

Total successful revenue: INR 6,457,573.

Premium generated the highest total revenue, while
Premium Plus recorded the highest average recharge.

#### Pandas Verification

The Premium plan result was independently verified
using Pandas merge() and groupby().

| Metric | SQL result | Pandas result |
|---|---:|---:|
| Total revenue | 1471199 | 1471199 |
| Average recharge | 860.35 | 860.35 |
| Distinct subscribers | 339 | 339 |

Both results matched exactly.

#### Q2. Subscribers Who Never Successfully Recharged

| Metric | Count |
|---|---:|
| Subscribers without successful recharges | 76 |
| Subscribers with zero months of tenure | 68 |

A LEFT JOIN preserves subscribers even when no
successful recharge record exists.

An INNER JOIN retains only matching records.
Therefore, all 76 subscribers without successful
recharges would be excluded from the result.

#### Q3. Subscriber Spending Rank Within Each City

Successful recharge amounts were aggregated for each
subscriber. Three SQL window functions were used:
RANK(), DENSE_RANK(), and ROW_NUMBER().

| City | RANK = 1 | ROW_NUMBER = 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Total ranked subscribers: 2324.

Kolkata's first four ranked subscribers:

| Subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

ROW_NUMBER() is the appropriate choice for selecting
exactly one top spender per city because subscriber_id
provides a deterministic tie-breaker, whereas RANK()
and DENSE_RANK() can return multiple first-ranked
subscribers when spending amounts are equal.

#### Q4. Running Recharge Total

Subscriber: TP00010

| Recharge ID | Date | Amount (INR) | Running total |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

Total successful recharges: 5.

Final running total: INR 2490.

#### Part A Validation

- Raw data audit matches reference values.
- Clean subscriber counts match reference values.
- Clean recharge counts match reference values.
- All 364 invalid recharge amounts were rebuilt.
- All three cleaned CSV files were generated.
- SQLite database was created successfully.
- All four SQL queries match reference results.
- Pandas revenue verification matches SQL.
- Missing subscriber values were not imputed.

Part A numerical acceptance criteria have been satisfied.


## Part B — Churn Prediction You Can Trust (28 Marks)

### B1. Business Problem Framing

The objective is to predict which subscribers are likely to cancel their Tata Play subscription in April 2026 using information available on or before 31 March 2026.

| Framing Question | Answer |
|---|---|
| What decision does the prediction drive? | Identify subscribers who should receive proactive retention attention. |
| Who acts and what do they do differently? | The retention desk contacts high-risk subscribers, investigates their concerns and provides eligible retention offers. |
| What is the exact target column? | churned |
| What type of target is it? | Binary categorical target: 0 = stayed, 1 = churned. |
| What does a wrong prediction cost? | INR 1,200 for a missed churner and INR 300 for an unnecessary retention offer. |

#### Class Balance

| Class | Subscribers | Percentage |
|---|---:|---:|
| Stayed (0) | 1886 | 78.58% |
| Churned (1) | 514 | 21.42% |
| Total | 2400 | 100% |

The dataset is imbalanced, so accuracy alone is insufficient for evaluating churn prediction.

### B2. Feature Engineering, Data Splitting and Leakage

#### Recharge Feature Engineering

Recharge history from 1 October 2025 to 31 March 2026 was used to construct three additional predictive features.

| Feature | Description | Missing Values |
|---|---|---:|
| n_success_6m | Number of successful recharges during the six-month observation window | 0 |
| n_failed_6m | Number of failed recharges during the six-month observation window | 0 |
| recency_days | Days since the most recent successful recharge as of 31 March 2026 | 76 |

Subscribers without recharge records receive zero for both recharge counts. Recency remains missing for subscribers without a successful recharge.

| Feature Engineering Checkpoint | Result |
|---|---:|
| Modelling table rows | 2400 |
| Modelling table columns | 20 |
| Numerical predictive features | 12 |
| Categorical predictive features | 4 |
| Total predictive features | 16 |
| Total successful recharges | 11442 |
| Total failed recharges | 1422 |
| Mean successful recharge count | 4.77 |
| Mean recency in days | 20.66 |

#### Numerical Features

1. tenure_months
2. age
3. add_on_count
4. monthly_recharge_inr
5. hours_watched_per_week
6. hd_hours_per_week
7. sports_hours_per_week
8. channels_watched
9. support_calls_90d
10. n_success_6m
11. n_failed_6m
12. recency_days

#### Categorical Features

1. city
2. plan_id
3. payment_mode
4. auto_renew

#### Stratified Data Splitting

The dataset was split using train_test_split with random_state=42 and stratification on the churn target.

First, 20% of the dataset was held out for testing. The remaining 80% was split using test_size=0.25 to create the training and validation sets.

| Dataset | Rows | Churned | Stayed | Churn Rate | Share |
|---|---:|---:|---:|---:|---:|
| Training | 1440 | 308 | 1132 | 21.39% | 60% |
| Validation | 480 | 103 | 377 | 21.46% | 20% |
| Test | 480 | 103 | 377 | 21.46% | 20% |

The training set is used for preprocessing, model fitting and cross-validation.

The validation set is used for model comparison, threshold optimisation and final model selection.

The test set is used only after the model and threshold have been fixed, for final evaluation and reproducibility verification.

Subscriber overlap between all three sets is zero.

#### Data Leakage Identification

The following columns are excluded from all production churn prediction models:

| Leakage Column | Reason for Exclusion |
|---|---|
| closure_request_logged | Recorded during the churn label window when a subscriber is leaving. |
| next_cycle_recharge_inr | Known only after the next recharge cycle is completed. |

The subscriber_id and churned columns are also excluded from predictive features.

#### Leakage Experiment

Two Random Forest pipelines were trained using n_estimators=100 and random_state=42.

For the leakage experiment, closure_request_logged was treated as categorical and next_cycle_recharge_inr as numerical. Missing recharge values were handled by the median imputer inside the pipeline.

| Experiment | Features | Validation Accuracy | Churn F1 |
|---|---:|---:|---:|
| With leakage | 18 | 0.983 | 0.961 |
| Without leakage | 16 | 0.823 | 0.514 |

Accuracy inflation caused by leakage: 0.160.

F1 inflation caused by leakage: 0.447.

The leaky model achieves misleadingly high performance because it uses information that becomes available after the prediction date. Such a model cannot be deployed reliably because these future observations would not exist when the retention desk needs to make its decision.

### B3. Preprocessing Without Leakage

A scikit-learn ColumnTransformer was implemented inside each model Pipeline.

| Feature Type | Imputation | Transformation |
|---|---|---|
| Numerical | SimpleImputer(strategy="median") | StandardScaler |
| Categorical | SimpleImputer(strategy="most_frequent") | OneHotEncoder(handle_unknown="ignore") |

All preprocessing components were fitted exclusively on training data.

#### Preprocessing Results

| Statistic | Actual Result |
|---|---:|
| Input predictive features | 16 |
| Output transformed features | 31 |
| Learned median age | 38.0 |
| Training tenure mean learned by scaler | 22.652778 |
| Full-data tenure mean | 22.46 |
| Training transformed rows | 1440 |
| Validation transformed rows | 480 |
| Missing values after training transformation | 0 |
| Missing values after validation transformation | 0 |

The training tenure mean differs from the full-data mean because the scaler learns its statistics from only the training subset rather than all subscribers.

The full-data mean was calculated for comparison only and was not used to fit the scaler.

### B4. Baseline Models and Overfitting

Four models were trained using the same permitted predictive features and preprocessing pipeline.

| Model | Training Accuracy | Validation Accuracy | Precision | Recall | Churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | 0.786 | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

The majority baseline achieves high accuracy by predicting every subscriber as staying, but it fails to identify any churners.

Logistic Regression achieved the highest validation F1 among the initial models.

Both unrestricted tree-based models achieved perfect training accuracy but lower validation performance, demonstrating overfitting.

#### Decision Tree Depth Experiment

| Maximum Depth | Training Accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.862 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Best maximum depth: 6.

Best validation F1: 0.545.

Training accuracy at the best depth: 0.883.

Increasing tree depth allows the model to learn increasingly specific training patterns, including noise. Beyond depth 6, training accuracy continues increasing while validation F1 generally decreases, indicating poorer generalisation.

### B5. Hyperparameter Tuning

GridSearchCV was performed using StratifiedKFold with the following configuration:

- n_splits=5
- shuffle=True
- random_state=42
- scoring="f1"
- refit=True

Preprocessing was included inside each pipeline and fitted independently within each cross-validation fold.

#### Logistic Regression Parameter Grid

| Parameter | Values |
|---|---|
| C | 0.01, 0.1, 1, 10, 100 |

Total combinations: 5.

Total cross-validation fits: 25.

#### Logistic Regression Grid Results

| C | Mean CV F1 | Standard Deviation |
|---:|---:|---:|
| 0.01 | 0.4149 | 0.0324 |
| 0.1 | 0.4996 | 0.0414 |
| 1 | 0.5031 | 0.0286 |
| 10 | 0.5047 | 0.0316 |
| 100 | 0.5073 | 0.0352 |

Best C: 100.

#### Random Forest Parameter Grid

| Parameter | Values |
|---|---|
| n_estimators | 50, 100, 150 |
| max_depth | 3, 4, 5, 6, 8 |
| max_features | 3, 4, 5 |

Total combinations: 45.

Total cross-validation fits: 225.

#### Top Five Random Forest Configurations

| n_estimators | max_depth | max_features | Mean CV F1 | Standard Deviation |
|---:|---:|---:|---:|---:|
| 100 | 8 | 5 | 0.4385 | 0.0614 |
| 50 | 8 | 5 | 0.4253 | 0.0645 |
| 150 | 8 | 4 | 0.4211 | 0.0476 |
| 150 | 8 | 5 | 0.4200 | 0.0551 |
| 50 | 8 | 4 | 0.4194 | 0.0227 |

Best Random Forest parameters:

- n_estimators=100
- max_depth=8
- max_features=5
- random_state=42

#### Cross-Validation Comparison

| Model | Combinations | CV Fits | Best Mean CV F1 | CV Standard Deviation |
|---|---:|---:|---:|---:|
| Logistic Regression | 5 | 25 | 0.5073 | 0.0352 |
| Random Forest | 45 | 225 | 0.4385 | 0.0614 |

Total cross-validation fits: 250, excluding the two final refits.

Logistic Regression is more consistent across the cross-validation folds at the selected configurations because it has a lower F1 standard deviation.

### B6. Cost-Sensitive Threshold Selection and Final Evaluation

The business cost function is:

Total Cost = 1200 x FN + 300 x FP

A missed churner costs INR 1,200, while an unnecessary retention offer costs INR 300.

Seventeen probability thresholds from 0.10 to 0.90, in increments of 0.05, were evaluated on the validation set.


#### Validation Cost Curves

| Threshold | LR Cost (INR) | RF Cost (INR) |
|---:|---:|---:|
| 0.10 | 65400 | 76800 |
| 0.15 | 61200 | 63600 |
| 0.20 | 56400 | 55800 |
| 0.25 | 60600 | 54300 |
| 0.30 | 61500 | 53100 |
| 0.35 | 62400 | 58800 |
| 0.40 | 63900 | 58200 |
| 0.45 | 66600 | 66000 |
| 0.50 | 72300 | 75600 |
| 0.55 | 75300 | 89700 |
| 0.60 | 79500 | 100500 |
| 0.65 | 80400 | 107100 |
| 0.70 | 85800 | 109200 |
| 0.75 | 88500 | 118800 |
| 0.80 | 91800 | 122400 |
| 0.85 | 98400 | 122400 |
| 0.90 | 109200 | 123600 |


#### Optimal Validation Thresholds

| Model | Best Threshold | Minimum Cost (INR) | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 56400 | 0.816 | 0.562 |
| Random Forest | 0.30 | 53100 | 0.738 | 0.613 |

#### Final Model Selection

Random Forest was selected because its minimum validation cost of INR 53,100 was INR 3,300 lower than Logistic Regression. It also achieved a higher validation F1 at the cost-optimal threshold, although Logistic Regression achieved higher recall. Logistic Regression is easier to explain to the retention desk through individual coefficients, whereas Random Forest can capture nonlinear relationships and feature interactions. The lower validation business cost justified selecting Random Forest, with feature importance used to communicate its main predictive signals.

The model and threshold were fixed before final test evaluation.

#### Final Test Set Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.20 | 0.30 |
| True Negatives | 275 | 310 |
| False Positives | 102 | 67 |
| False Negatives | 17 | 29 |
| True Positives | 86 | 74 |
| Accuracy | 0.752 | 0.800 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 | 0.591 | 0.607 |
| Total Cost (INR) | 51000 | 54900 |

#### Business Policy Comparison

| Policy | Test Cost (INR) |
|---|---:|
| No retention action | 123600 |
| Offer retention deals to everyone | 113100 |
| Logistic Regression | 51000 |
| Selected Random Forest | 54900 |

Although Logistic Regression produced a lower test cost, the selected model was not changed because final model selection must depend on validation results rather than test performance.

#### Selected Model Business Impact

| Metric | Result |
|---|---:|
| Selected model | Random Forest |
| Decision threshold | 0.30 |
| Test subscribers | 480 |
| Actual churners | 103 |
| Predicted churners | 141 |
| Correctly identified churners | 74 |
| Test cost (INR) | 54900 |
| No-action cost (INR) | 123600 |
| Estimated cost savings (INR) | 68700 |
| Estimated cost reduction | 55.58% |
| Cost as percentage of no-action cost | 44.42% |

These savings are estimates under the specified synthetic business cost function, not measured real-world revenue savings.

#### Acceptance Criteria

| Requirement | Actual Result | Status |
|---|---:|---|
| Test cost <= INR 74160 | INR 54900 | PASS |
| Recall >= 0.55 | 0.718 | PASS |
| F1 >= 0.50 | 0.607 | PASS |

All three mandatory model performance criteria were satisfied.

### B7. Model Explainability, Persistence and Scoring

#### Random Forest Feature Importance

Feature names were obtained using the fitted preprocessor's get_feature_names_out() method.

| Rank | Feature | Importance | Business Interpretation |
|---:|---|---:|---|
| 1 | num__support_calls_90d | 0.196122 | Support interaction frequency is the strongest predictive signal and may indicate unresolved customer concerns. |
| 2 | num__recency_days | 0.090646 | Time since the last successful recharge provides information about payment engagement. |
| 3 | num__tenure_months | 0.081846 | Subscription duration provides information about customer loyalty and lifecycle. |
| 4 | num__n_success_6m | 0.078591 | Successful recharge frequency reflects payment activity and subscription continuity. |
| 5 | num__hd_hours_per_week | 0.066802 | HD viewing behaviour provides information about service engagement. |

Feature importance indicates predictive relevance, not the direction of an effect or a causal relationship.

#### Logistic Regression Coefficients

| Feature | Coefficient | Sign | Business Interpretation |
|---|---:|---|---|
| num__support_calls_90d | 1.074682 | Positive | More support calls are associated with higher churn odds. |
| num__tenure_months | -0.511159 | Negative | Longer subscription tenure is associated with lower churn odds. |
| num__n_failed_6m | 0.211074 | Positive | More failed recharges are associated with higher churn odds. |

These coefficients describe associations with churn while holding other model features constant. Numerical features were standardised before model fitting.

#### Model Persistence

The selected Random Forest pipeline was saved using joblib.dump and reloaded using joblib.load.

Output path: outputs/churn_model.joblib

| Persistence Check | Result |
|---|---|
| Model saved | PASS |
| Model reloaded | PASS |
| Original and reloaded probabilities identical | True |
| Threshold-based predictions identical | True |
| Default predictions identical | True |
| Reloaded decision threshold | 0.30 |
| Reproduced confusion matrix | TN=310, FP=67, FN=29, TP=74 |
| Model file size | 1533210 bytes |

The complete fitted preprocessing pipeline and classifier are stored together. The selected decision threshold is stored as the decision_threshold_ attribute.

The persistence script dynamically reproduces hyperparameter tuning using the original training subset and five-fold stratified cross-validation. It then reuses the shared model-selection function to select the fitted pipeline and decision threshold using minimum validation cost. Test features are accessed only after model and threshold selection are complete. The selected pipeline is saved with its decision threshold, reloaded, and verified against the original predictions.

#### Test Scores

Output path: outputs/test_scores.csv

The CSV contains exactly the following columns:

- subscriber_id
- churn_probability
- churned

| Validation Check | Result |
|---|---:|
| Rows | 480 |
| Columns | 3 |
| Unique subscriber IDs | 480 |
| Actual churners | 103 |
| Predicted churners | 141 |
| Missing values | 0 |
| File size | 14766 bytes |

#### Churn Probability Summary

| Statistic | Value |
|---|---:|
| Count | 480 |
| Mean | 0.230660 |
| Standard deviation | 0.185963 |
| Minimum | 0.006471 |
| 25th percentile | 0.086473 |
| Median | 0.167538 |
| 75th percentile | 0.341476 |
| Maximum | 0.851877 |

#### Sample Test Scores

| subscriber_id | churn_probability | churned |
|---|---:|---:|
| TP02319 | 0.053717 | 0 |
| TP00393 | 0.121005 | 0 |
| TP01980 | 0.137223 | 0 |
| TP00432 | 0.080790 | 0 |
| TP01395 | 0.227682 | 0 |
| TP00196 | 0.365573 | 0 |
| TP02306 | 0.165143 | 0 |
| TP01612 | 0.071478 | 0 |
| TP00532 | 0.826125 | 1 |
| TP00826 | 0.310618 | 1 |

#### Data Leakage Prevention and Evaluation Order

1. Construct permitted predictive features using information available on or before 31 March 2026.
2. Create stratified training, validation and test subsets.
3. Fit preprocessing and baseline models using training rows only.
4. Perform hyperparameter tuning through cross-validation within the training subset.
5. Evaluate candidate models and select cost-sensitive thresholds using validation rows.
6. Select and freeze the final model and threshold using validation cost.
7. Evaluate the fixed models on the held-out test subset.
8. Reproduce training-only hyperparameter tuning and validation-only model and threshold selection through the shared selection function. Persist the selected fitted pipeline, verify identical predictions after reloading, and generate test scores.

No imputer, scaler, encoder or threshold search saw test rows during fitting or selection. The held-out test subset is reused for deterministic evaluation, model persistence verification and reproducibility checks. Test results are not used to choose hyperparameters, models or decision thresholds.

The test dataset was not used for hyperparameter tuning or final model selection.

The two leakage columns were excluded from all production churn models and used only in the explicitly required leakage demonstration.

### Part B Completion Status

- [x] Business problem framing
- [x] Class balance verification
- [x] Recharge feature engineering
- [x] Stratified data splitting
- [x] Data leakage demonstration
- [x] Preprocessing pipeline
- [x] Preprocessing statistics verification
- [x] Baseline model comparison
- [x] Decision tree depth experiment
- [x] Hyperparameter tuning
- [x] Cost-sensitive threshold selection
- [x] Final test evaluation
- [x] Model explainability
- [x] Model persistence and reload verification
- [x] Test scores generation
- [x] Results documentation

All Part B implementation and numerical acceptance checks passed.



## Part C — Segments, Spend Model and Revenue at Risk (18 Marks)

Part C combines unsupervised customer segmentation, regression-based spend prediction and churn probabilities to prioritise subscribers for retention intervention.

### C1. K-Means Clustering (5 Marks)

#### Clustering Configuration

| Parameter | Value |
|---|---|
| Total subscribers | 2,400 |
| Number of clustering features | 3 |
| Preprocessing | StandardScaler |
| Algorithm | KMeans |
| K values evaluated | 2–8 |
| n_init | 10 |
| random_state | 42 |
| Selected K | 4 |

Clustering features:

- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

The churned column was excluded from clustering.

#### StandardScaler Statistics

| Feature | Mean | Scale |
|---|---:|---:|
| tenure_months | 22.460000 | 15.303351 |
| hours_watched_per_week | 18.359208 | 10.413543 |
| monthly_recharge_inr | 557.301250 | 261.045940 |

The transformed dataset contains 2,400 rows and three features. All transformed features have approximately zero mean and unit population standard deviation, with no missing values.

#### K-Means Experiment Results

| K | Inertia | Silhouette Score | Inertia Reduction (%) |
|---:|---:|---:|---:|
| 2 | 3728.22 | 0.4199 | — |
| 3 | 2812.96 | 0.3464 | 24.550 |
| 4 | 2193.93 | 0.3400 | 22.006 |
| 5 | 1781.09 | 0.3434 | 18.817 |
| 6 | 1502.48 | 0.3440 | 15.643 |
| 7 | 1292.83 | 0.3638 | 13.953 |
| 8 | 1191.42 | 0.3355 | 7.844 |

#### Selection of K

K=4 was selected as a practical balance between cluster compactness, silhouette score and business interpretability. Moving from K=3 to K=4 reduces inertia by 22.006%, while further increases provide progressively smaller absolute inertia improvements.

Increasing K allows observations to be assigned to more centroids, reducing the optimal within-cluster sum of squared distances; therefore K=8 achieves lower inertia than K=2 in this experiment. K=2 has the highest silhouette score because the data can be separated more clearly into two broad groups. Neither metric alone determines the best business segmentation, because the retention desk requires sufficiently detailed and actionable customer groups.

The four selected segments are Budget, Regular, Premium and At-Risk.

### C2. Segment Profiling, Naming and Assignment (4 Marks)

#### Customer Segment Profiles

| Segment ID | Segment Name | Size | Mean Tenure (Months) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate (%) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Budget | 593 | 23.5835 | 7.0771 | 301.3255 | 22.4283 |
| 1 | Regular | 543 | 34.1621 | 22.2389 | 559.7274 | 13.4438 |
| 2 | Premium | 480 | 34.2021 | 33.6390 | 942.3229 | 10.6250 |
| 3 | At-Risk | 784 | 6.3163 | 14.8508 | 513.5077 | 32.7806 |

Total subscribers: 2,400.

#### Business Interpretation and Recommended Actions

| Segment | Interpretation | Recommended Action |
|---|---|---|
| Budget | Lowest average monthly recharge and low viewing engagement | Recommend affordable plans and suitable recharge options |
| Regular | Established subscribers with moderate spending and engagement | Provide personalised engagement and relevant content offers |
| Premium | Highest average monthly recharge and strong viewing engagement | Provide loyalty benefits and premium offers |
| At-Risk | Short-tenure subscribers with the highest observed churn rate | Contact proactively and resolve service concerns |

The Premium segment was identified using the highest mean monthly recharge.

The At-Risk segment was identified using the highest observed churn rate.

Cluster IDs are arbitrary labels and do not represent rankings or an ordered scale.

The churned column was used only to describe the clusters after fitting, never to construct the clusters.

#### Manual Assignment of a New Subscriber

New subscriber details:

| Feature | Value |
|---|---:|
| Tenure | 4 months |
| Weekly viewing hours | 15 |
| Monthly recharge | INR 520 |

The StandardScaler transformation is:

z = (x - mean) / scale

Manual calculations:

- Tenure: (4 - 22.460000) / 15.303351 = -1.206272
- Weekly hours: (15 - 18.359208) / 10.413543 = -0.322581
- Monthly recharge: (520 - 557.301250) / 261.045940 = -0.142892

Standardised subscriber vector:

(-1.206272, -0.322581, -0.142892)

#### Scaled Cluster Centroids

| Segment ID | Segment | Tenure | Weekly Hours | Monthly Recharge |
|---:|---|---:|---:|---:|
| 0 | Budget | 0.073414 | -1.083411 | -0.980578 |
| 1 | Regular | 0.762852 | 0.372675 | 0.007458 |
| 2 | Premium | 0.767288 | 1.467296 | 1.474919 |
| 3 | At-Risk | -1.055969 | -0.337899 | -0.166713 |

Euclidean distance formula:

d = sqrt((z1 - c1)^2 + (z2 - c2)^2 + (z3 - c3)^2)

#### Manual Euclidean Distance Calculations

Budget:

d = sqrt(1.637594 + 0.578862 + 0.701718)

d = 1.708266

Regular:

d = sqrt(3.877448 + 0.483380 + 0.022605)

d = 2.093665

Premium:

d = sqrt(3.894939 + 3.203659 + 2.617311)

d = 3.117035

At-Risk:

d = sqrt(0.022591 + 0.000235 + 0.000567)

d = 0.152947

Displayed intermediate values are rounded; distances were calculated using full-precision values.

#### Assignment Results

| Segment ID | Segment | Distance |
|---:|---|---:|
| 3 | At-Risk | 0.152947 |
| 0 | Budget | 1.708266 |
| 1 | Regular | 2.093665 |
| 2 | Premium | 3.117035 |

The nearest centroid is segment 3, At-Risk.

- Manual assignment: 3
- KMeans.predict assignment: 3
- Nearest distance: 0.152947
- Second nearest distance: 1.708266
- Manual and predicted assignments agree: True

#### Segment Output

File: `outputs/segments.csv`

| Validation | Result |
|---|---|
| Rows | 2,400 |
| Columns | 3 |
| Unique subscriber IDs | 2,400 |
| Distinct segments | 4 |
| Missing values | 0 |
| Duplicate subscriber IDs | 0 |

Required columns:

- subscriber_id
- segment_id
- segment_name

### C3. Collinearity and Spend Prediction (7 Marks)

#### C3(a). Correlation Analysis

The Pearson correlation matrix was calculated for the four viewing-related features using all 2,400 clean subscribers.

| Feature | Weekly Hours | HD Hours | Sports Hours | Channels Watched |
|---|---:|---:|---:|---:|
| Weekly Hours | 1.0000 | 0.9788 | 0.9469 | 0.9378 |
| HD Hours | 0.9788 | 1.0000 | 0.9267 | 0.9208 |
| Sports Hours | 0.9469 | 0.9267 | 1.0000 | 0.8914 |
| Channels Watched | 0.9378 | 0.9208 | 0.8914 | 1.0000 |

#### Highly Correlated Feature Pairs

| Feature 1 | Feature 2 | Correlation |
|---|---|---:|
| hours_watched_per_week | hd_hours_per_week | 0.9788 |
| hours_watched_per_week | sports_hours_per_week | 0.9469 |
| hours_watched_per_week | channels_watched | 0.9378 |
| hd_hours_per_week | sports_hours_per_week | 0.9267 |
| hd_hours_per_week | channels_watched | 0.9208 |

Total distinct feature pairs with absolute correlation greater than 0.9: 5.

The correlation between sports_hours_per_week and channels_watched is 0.8914 and is therefore excluded from the above list.

These results demonstrate substantial multicollinearity among viewing-related predictors.

#### C3(b). Spend Prediction Dataset

Only subscribers with churned = 0 were used to train and evaluate the spend prediction models.

| Dataset Property | Value |
|---|---:|
| Total clean subscribers | 2,400 |
| Stayed subscribers | 1,886 |
| Excluded churners | 514 |
| Training rows | 1,508 |
| Test rows | 378 |
| Predictive features | 7 |
| Test fraction | 0.20 |
| Random state | 42 |

Target column: next_cycle_recharge_inr.

Predictive features:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

The target and churn label were excluded from the predictive features.

#### Regression Pipelines

Three regression pipelines were constructed:

1. StandardScaler + LinearRegression
2. StandardScaler + Ridge
3. StandardScaler + Lasso(max_iter=10000)

The scaler was fitted inside each pipeline using training rows only, including within each cross-validation fold.

#### Hyperparameter Tuning

Ridge and Lasso were tuned using GridSearchCV with:

- cv = 5
- scoring = "r2"
- Alpha grid: [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
- Parameter combinations per regularised model: 10
- Cross-validation fits per regularised model: 50
- Total regularised-model CV fits: 100

Linear Regression was also evaluated using five-fold cross-validation on the training data.

#### Grid Search Results

| Alpha | Ridge Mean CV R2 | Lasso Mean CV R2 |
|---:|---:|---:|
| 0.001 | 0.994115 | 0.994115 |
| 0.01 | 0.994115 | 0.994115 |
| 0.1 | 0.994115 | 0.994121 |
| 0.5 | 0.994114 | 0.994118 |
| 1 | 0.994113 | 0.994106 |
| 2 | 0.994109 | 0.994073 |
| 3 | 0.994102 | 0.994011 |
| 10 | 0.993991 | 0.992884 |
| 30 | 0.993203 | 0.982967 |
| 100 | 0.986712 | 0.875750 |

Best Ridge alpha: 0.01.

Best Lasso alpha: 0.1.

Best parameters were selected using full-precision cross-validation scores, not the rounded values displayed in the table.

#### Final Regression Model Comparison

| Model | Best Alpha | Mean CV R2 | CV Std | Test R2 | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.994115 | 0.000737 | 0.992995 | 20.156735 | 24.701481 |
| Ridge | 0.01 | 0.994115 | 0.000737 | 0.992995 | 20.156357 | 24.701032 |
| Lasso | 0.1 | 0.994121 | 0.000742 | 0.993025 | 20.113494 | 24.648755 |

All three models achieved approximately 0.993 test R2, with MAE close to INR 20 and RMSE close to INR 25.

Lasso achieved marginally better test metrics and produced a more compact model. The tuned Ridge pipeline is used for the revenue-at-risk calculation as required by Task C4.

These regression metrics describe prediction performance on subscribers who stayed, not on subscribers who churned.

#### C3(c). Lasso Feature Selection

Standardised regression coefficients:

| Feature | Linear Regression | Ridge | Lasso |
|---|---:|---:|---:|
| monthly_recharge_inr | 269.901862 | 269.897828 | 269.599989 |
| tenure_months | 0.008462 | 0.008374 | 0.000000 |
| hours_watched_per_week | -5.194177 | -5.181962 | 0.000000 |
| hd_hours_per_week | 33.833358 | 33.825955 | 30.980261 |
| sports_hours_per_week | 25.160080 | 25.158235 | 23.867188 |
| channels_watched | 0.981151 | 0.980963 | 0.000000 |
| support_calls_90d | -1.025967 | -1.025946 | -0.930926 |

Model intercepts:

| Model | Intercept |
|---|---:|
| Linear Regression | 673.798641 |
| Ridge | 673.798641 |
| Lasso | 673.798641 |

Features with exactly zero Lasso coefficients:

- tenure_months
- hours_watched_per_week
- channels_watched

Lasso retained four out of seven features, removing three features (42.86%).

Lasso uses an L1 penalty that can shrink weak or redundant feature coefficients exactly to zero. When several predictors contain similar information, Lasso can retain a subset of them and remove others without substantially reducing predictive performance.

#### C3(d). Coefficient Stability Experiment

The stability experiment compared ordinary Linear Regression with Ridge(alpha=30) using five random 80% subsamples of the regression training dataset.

| Parameter | Value |
|---|---|
| Original training rows | 1,508 |
| Sampling fraction | 0.8 |
| Rows per subsample | 1,206 |
| Random seeds | 0, 1, 2, 3, 4 |
| Ridge alpha | 30 |
| Examined coefficient | hours_watched_per_week |
| Standard deviation | Population (ddof=0) |
| Test rows used for fitting | 0 |

Each subsample used a newly fitted StandardScaler and regression pipeline.

#### Subsample Coefficient Results

| Random Seed | Sample Rows | Linear Regression Coefficient | Ridge Coefficient |
|---:|---:|---:|---:|
| 0 | 1206 | -5.731495 | 13.259816 |
| 1 | 1206 | -1.712164 | 15.553740 |
| 2 | 1206 | -4.838557 | 13.581189 |
| 3 | 1206 | -7.736449 | 13.023673 |
| 4 | 1206 | -4.733469 | 13.786055 |

#### Stability Summary

| Model | Mean Coefficient | Population Std | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Linear Regression | -4.950427 | 1.945144 | -7.736449 | -1.712164 |
| Ridge (alpha=30) | 13.840895 | 0.895522 | 13.023673 | 15.553740 |

Coefficient variability reduction:

(1.945144 - 0.895522) / 1.945144 × 100 = 53.96%.

Ridge produced substantially more stable coefficients across the five subsamples.

Highly correlated predictors can cause individual regression coefficients to vary considerably even when overall predictive accuracy remains high. Ridge regularisation reduces this sensitivity by penalising large coefficients, but coefficient stability alone does not establish causal relationships or guarantee that individual coefficients are unbiased.

### C4. Revenue at Risk (2 Marks)

#### Methodology

The churn probabilities from Part B were joined with subscriber features and customer segment assignments.

The best Ridge spend pipeline, selected through training-only cross-validation, was used to predict next-cycle recharge for all 480 Part B test subscribers, including subscribers who actually churned.

Ridge configuration:

- Best alpha: 0.01
- Training rows: 1,508
- Best mean CV R2: 0.994115

Revenue at risk was calculated as:

revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr

All 480 subscribers were ranked in descending order of revenue at risk, using subscriber ID as a deterministic tie-breaker.

Actual churn labels were not used to calculate the ranking.

#### Top 15 Retention Priority Subscribers

| Rank | Subscriber ID | Churn Probability | Predicted Recharge (INR) | Revenue at Risk (INR) | Segment | Actual Churn |
|---:|---|---:|---:|---:|---|---:|
| 1 | TP00798 | 0.817617 | 973.55 | 796.00 | Premium | 1 |
| 2 | TP02346 | 0.727023 | 1012.06 | 735.79 | Premium | 1 |
| 3 | TP02228 | 0.582773 | 1194.10 | 695.89 | Premium | 1 |
| 4 | TP00923 | 0.531902 | 1298.76 | 690.81 | Premium | 1 |
| 5 | TP00986 | 0.704551 | 908.66 | 640.20 | At-Risk | 1 |
| 6 | TP00453 | 0.575806 | 1037.07 | 597.15 | At-Risk | 1 |
| 7 | TP00061 | 0.688686 | 866.39 | 596.67 | At-Risk | 1 |
| 8 | TP01620 | 0.653276 | 893.39 | 583.63 | At-Risk | 1 |
| 9 | TP00188 | 0.657227 | 784.09 | 515.33 | Regular | 1 |
| 10 | TP02317 | 0.442878 | 1116.04 | 494.27 | Premium | 1 |
| 11 | TP01548 | 0.366243 | 1320.75 | 483.71 | Premium | 0 |
| 12 | TP01015 | 0.402137 | 1195.13 | 480.60 | Premium | 0 |
| 13 | TP00834 | 0.651290 | 726.82 | 473.37 | At-Risk | 1 |
| 14 | TP00447 | 0.443485 | 1059.25 | 469.76 | At-Risk | 0 |
| 15 | TP02113 | 0.745417 | 621.59 | 463.35 | Regular | 1 |

#### Revenue-at-Risk Summary

| Metric | Result |
|---|---:|
| Total test subscribers scored | 480 |
| Actual churners in full test set | 103 |
| Priority subscribers | 15 |
| Actual churners in top 15 | 12 |
| Actual stayed subscribers in top 15 | 3 |
| Precision at 15 | 0.8000 |
| Actual churn percentage in top 15 | 80.00% |
| Minimum required actual churners | 9 |
| Total top 15 revenue at risk | INR 8,716.53 |
| Total revenue at risk across 480 subscribers | INR 63,005.13 |

Totals were calculated using full-precision values before display rounding.

#### Priority Segment Distribution

| Segment | Priority Subscribers | Actual Churners |
|---|---:|---:|
| Premium | 7 | 5 |
| At-Risk | 6 | 5 |
| Regular | 2 | 2 |
| Budget | 0 | 0 |
| Total | 15 | 12 |

The priority list concentrates on subscribers with a combination of high predicted churn probability and high predicted recharge value.

#### Required Output

File: `outputs/retention_priority.csv`

Required columns:

- subscriber_id
- churn_probability
- predicted_next_recharge_inr
- revenue_at_risk_inr
- segment_name
- churned

| Validation | Result |
|---|---|
| Rows | 15 |
| Columns | 6 |
| Unique subscriber IDs | 15 |
| Missing values | 0 |
| Sorted by revenue at risk | True |
| Revenue-at-risk formula verified | True |
| Actual churners | 12 |
| Minimum nine churners criterion | PASS |

#### Evaluation Limitation

This priority list is built from test-set subscribers whose outcomes are already known, so it illustrates the prioritisation method and is not a forward-looking evaluation.

The spend model uses a separate train/test split from the churn model, and some Part B test subscribers may therefore appear in the spend model's training data. Furthermore, the spend model was evaluated only on subscribers who stayed; its predictions for churned subscribers represent estimated recharge amounts conditional on continued subscription.

The reported revenue-at-risk values are model-based estimates rather than guaranteed recoverable revenue.

### Part C Acceptance Criteria

| Acceptance Criterion | Result |
|---|---|
| K-Means inertia and silhouette results match references | PASS |
| Final K selected and justified | PASS |
| All four customer segments profiled and named | PASS |
| Premium and At-Risk segments correctly identified | PASS |
| Manual subscriber assignment agrees with KMeans.predict | PASS |
| Five highly correlated feature pairs identified | PASS |
| Three regression models evaluated | PASS |
| Ridge and Lasso tuned using training-only cross-validation | PASS |
| Lasso zero coefficients match references | PASS |
| Ridge coefficient variability lower than Linear Regression | PASS |
| segments.csv contains 2,400 rows and three columns | PASS |
| retention_priority.csv contains 15 rows and six columns | PASS |
| At least nine actual churners in top 15 | PASS |
| Retrospective evaluation limitation documented | PASS |

Part C implementation and numerical acceptance checks are complete.


## Part D — Support Copilot (38 Marks)

Part D implements the language-model components of the Tata
Play Subscriber Retention and Support Copilot, including
reliable API communication, ticket classification, structured
information extraction, policy retrieval and personalised
retention briefs.

The supplied offline mock_llm.py is used by default, allowing
the project to run without API credentials, paid services or
network requests for language-model inference.

### D1. Reliable LLM Client (6 Marks)

#### Implementation Files

| File | Purpose |
|---|---|
| src/llm_client.py | Reusable chat-completion client |
| src/llm_client_demo.py | Four mandatory API demonstrations |
| src/llm_client_tests.py | Additional automated reliability tests |
| mock_llm.py | Supplied unmodified offline LLM simulator |

#### Client Interface

The reusable function is:

`call_llm(messages, temperature=0.0, max_tokens=300)`

The function returns generated response text only after
receiving HTTP status 200.

#### API Configuration

| Parameter | Value |
|---|---|
| Default mode | mock |
| Endpoint | https://openrouter.ai/api/v1/chat/completions |
| Model | openai/gpt-4o-mini |
| Default temperature | 0.0 |
| Default max_tokens | 300 |
| Content-Type | application/json |
| Authorization | Bearer token |
| Request timeout | 30 seconds |
| Maximum retries | 3 |
| Base retry delay | 0.05 seconds |

The request payload contains model, messages, temperature
and max_tokens.

The offline mode uses a non-secret placeholder token.
No real API key is hardcoded in the source code.

#### HTTP Status Handling

| HTTP Status | Meaning | Client Behaviour |
|---|---|---|
| 200 | Success | Return generated text |
| 400 | Bad request | Raise error without retry |
| 401 | Unauthorized | Raise error without retry |
| 404 | Endpoint not found | Raise error without retry |
| 429 | Rate limited | Retry using exponential backoff |
| Other unsuccessful statuses | Unexpected API error | Raise error without retry |

Only HTTP 429 responses trigger automatic retries.

The maximum number of POST attempts for one logical request
is four: one initial attempt and three retries.

#### Exponential Backoff

The retry delay is calculated using:

delay = BASE_DELAY × 2^n

where BASE_DELAY = 0.05 seconds and n = 0, 1, 2.

| Retry Number | n | Delay (Seconds) |
|---|---:|---:|
| 1 | 0 | 0.05 |
| 2 | 1 | 0.10 |
| 3 | 2 | 0.20 |

If the fourth POST attempt also returns HTTP 429, the
client raises a clear RuntimeError indicating that the
maximum number of retries has been exhausted.

#### Token Truncation Handling

The client inspects the finish_reason field of every
successful response.

When finish_reason is "length", the client logs a warning
indicating that the response was truncated and returns
the available response text.

#### Mandatory Demonstration A: HTTP Errors

The mock was reset before each independent request.

| Experiment | Expected Status | Actual Status | Result |
|---|---:|---:|---|
| Missing Authorization header | 401 | 401 | PASS |
| Incorrect API endpoint | 404 | 404 | PASS |

Both HTTP status codes matched the reference results.

#### Mandatory Demonstration B: Token Truncation

The mock was reset before the experiment.

The request used max_tokens=3.

| Metric | Actual Result |
|---|---|
| HTTP status | 200 |
| Maximum tokens | 3 |
| Returned text | I do |
| Finish reason | length |
| Client truncation warning | Displayed |
| Result | PASS |

The following warning was generated:

`WARNING: LLM response truncated: finish_reason=length`

The returned text is incomplete because the response
reached the configured token limit.

#### Mandatory Demonstration C: Conversation Memory

The mock was reset before each independent experiment.

Experiment 1: Without conversation history.

Messages:

- User: What is my name?

Actual response:

`I do not know your name.`

Experiment 2: With conversation history.

Messages:

- User: My name is Asha.
- Assistant: Nice to meet you, Asha.
- User: What is my name?

Actual response:

`Your name is Asha.`

| Experiment | Expected Response | Actual Response | Result |
|---|---|---|---|
| Without history | I do not know your name. | I do not know your name. | PASS |
| With history | Your name is Asha. | Your name is Asha. | PASS |

The chat API is stateless between independent requests.
Conversation history must be included in the messages
payload to provide context from earlier turns.

#### Mandatory Demonstration D: Rate-Limit Recovery

The mock was reset before executing 30 logical requests.

The supplied mock returns HTTP 429 on every ninth POST
call. The client automatically retries these responses.

| Metric | Expected | Actual | Result |
|---|---:|---:|---|
| Requested logical calls | 30 | 30 | PASS |
| Completed logical requests | 30 | 30 | PASS |
| Rate-limited responses | 3 | 3 | PASS |
| Recovered rate-limit responses | 3 | 3 | PASS |
| Successful HTTP responses | 30 | 30 | PASS |
| Total POST calls | 33 | 33 | PASS |
| Failed logical requests | 0 | 0 | PASS |

Rate-limit responses occurred during logical requests
9, 17 and 25, corresponding to POST attempts 9, 18 and 27.

Each rate-limit response was recovered after one retry
with a delay of 0.05 seconds.

All 30 logical requests completed successfully.

All four mandatory demonstrations were executed twice
and produced identical results.

#### Additional Automated Reliability Tests

Python's standard-library unittest and unittest.mock
modules were used to verify additional edge cases.

| Test | Actual Result |
|---|---|
| HTTP 400 raises without retry | PASS |
| HTTP 401 raises without retry | PASS |
| HTTP 404 raises without retry | PASS |
| Recovery after three consecutive HTTP 429 responses | PASS |
| Persistent HTTP 429 raises after three retries | PASS |
| Exact exponential backoff delays | PASS |
| Live mode rejects missing API key | PASS |
| Live mode uses requests.post | PASS |
| Live request headers and payload verified | PASS |
| No real network requests during tests | PASS |

Automated test summary:

| Metric | Result |
|---|---:|
| Test methods executed | 5 |
| Passed | 5 |
| Failed | 0 |
| Errors | 0 |
| Execution time (seconds) | 0.710 |
| Real network requests | 0 |

The simulated retry-exhaustion experiment verified four
POST attempts and three retries.

The simulated recovery experiment verified the exact
backoff sequence:

`[0.05, 0.1, 0.2]`

Sleep calls were mocked in the automated edge-case tests
to verify the configured delays without unnecessary waiting.

#### Optional Live API Mode

The default mode is offline and requires no API key.

The same call_llm function supports a real OpenRouter
endpoint through environment configuration alone.

Supported environment variables:

| Variable | Purpose |
|---|---|
| LLM_MODE | Select mock or live mode |
| OPENROUTER_API_KEY | API credential required only in live mode |

To explicitly select offline mode in PowerShell:

```powershell
$env:LLM_MODE = "mock"
```

To optionally configure live mode:

```powershell
$env:LLM_MODE = "live"
$env:OPENROUTER_API_KEY = Read-Host "Enter API key" -MaskInput
```

When live mode is selected, the client uses requests.post
instead of mock_llm.post and reads the API key from the
environment.

To return to offline mode and clear the credential:

```powershell
$env:LLM_MODE = "mock"
Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
```

No source-code changes are required to switch modes.

Live API access may require an external account and
credits. It is optional and is not required to reproduce
or grade this project.

Live-mode configuration was verified using simulated
responses. No real API call was made.

API credentials must never be committed to the repository.

#### D1 Acceptance Criteria

- [x] Required call_llm function implemented
- [x] Authorization and Content-Type headers
- [x] Required model and request payload
- [x] Offline mock used by default
- [x] Generated text returned only on HTTP 200
- [x] Clear HTTP 400, 401 and 404 errors
- [x] Retries restricted to HTTP 429
- [x] Maximum three retries
- [x] Correct exponential backoff
- [x] Token truncation warning
- [x] Conversation memory demonstration
- [x] Exactly 30 successful requests from 33 POST calls
- [x] Exactly three rate-limit responses recovered
- [x] Optional live-mode configuration
- [x] No hardcoded real API credentials
- [x] Function docstrings
- [x] All four mandatory demonstrations passed
- [x] All five additional automated tests passed

All D1 implementation and acceptance checks passed.


### D2. Prompt Design and Few-Shot Classification (6 Marks)

#### Implementation Files

| File | Purpose |
|---|---|
| src/ticket_classifier.py | Classification experiments and evaluation |
| src/llm_client.py | Reusable reliable LLM client |
| data/raw/tickets.csv | Support ticket dataset |
| data/raw/few_shot_examples.csv | Labelled few-shot examples |
| outputs/ticket_classification.csv | Classification predictions |

#### Dataset Preparation

The original dataset contains 150 support tickets.
Four unreadable tickets containing only "..." were
excluded from the classification experiments.

| Metric | Count |
|---|---:|
| Original support tickets | 150 |
| Unreadable tickets | 4 |
| Readable tickets | 146 |
| Few-shot examples | 13 |
| Allowed classification categories | 4 |

Excluded tickets:

| Ticket ID | Text | True Category |
|---|---|---|
| T0018 | ... | billing |
| T0059 | ... | signal |
| T0104 | ... | billing |
| T0141 | ... | billing |

Readable ticket distribution:

| Category | Ticket Count |
|---|---:|
| billing | 50 |
| signal | 34 |
| plan_change | 37 |
| cancellation | 25 |
| Total | 146 |

Few-shot example distribution:

| Category | Example Count |
|---|---:|
| billing | 4 |
| signal | 3 |
| plan_change | 3 |
| cancellation | 3 |
| Total | 13 |

All readable ticket IDs are unique, and all true
categories belong to the four allowed labels.

#### LangChain Classification Pipeline

The classifier uses ChatPromptTemplate.from_messages()
to construct system and human messages.

A plain Python adapter function converts the LangChain
prompt value into chat API messages using to_messages().

The role mapping is:

| LangChain Role | API Role |
|---|---|
| system | system |
| human | user |
| ai | assistant |

The adapter calls the reusable call_llm() function
implemented in D1.

The classification chain is constructed using the
LangChain pipe operator:

`prompt | llm_adapter | StrOutputParser()`

All experiments use temperature=0.0 and max_tokens=300.

The same 146 readable tickets are processed in their
original file order for each experiment.

The supplied mock is reset before each independent run
to ensure reproducible comparisons.

#### Experiment 1: Weak Prompt

System prompt:

```
TICKET CLASSIFIER. Classify the ticket.
```

The weak prompt does not specify an exact output format
or constrain the response to one of the allowed labels.

Example response for ticket T0001:

```
This looks like a cancellation ticket because the
customer mentions cancel.
```

Although this response contains the correct category,
it is not a valid standalone classification label.

All 146 weak-prompt responses failed the strict
output-format requirement.

No post-processing was used to extract labels from
explanatory responses.

#### Experiment 2: Strong Zero-Shot Prompt

System prompt:

```
TICKET CLASSIFIER.
You are a Tata Play customer support ticket classifier.
Classify the customer's ticket into exactly one of the
following four categories:
billing: recharge, payment, charges or refund issues.
signal: signal, picture, channels or technical issues.
plan_change: changes to subscription plans or packs.
cancellation: closing or stopping the subscription.
Respond with only the label.
Do not create new labels.
Do not include explanations or additional text.
```

The strong prompt provides a role, classification task,
four allowed categories, category descriptions, an exact
output-format instruction and a restriction against
creating new labels.

All 146 responses were valid standalone labels.

Of these, 123 predictions matched the true categories.

#### Experiment 3: Few-Shot Prompt

The few-shot prompt extends the strong zero-shot prompt
with all 13 labelled examples supplied in
data/raw/few_shot_examples.csv.

Each example uses the exact format:

```
Ticket: <ticket text>
Label: <label>
```

Examples are appended to the system prompt in their
original CSV order.

The examples demonstrate the expected relationship
between ticket wording and the correct category.

All 146 responses were valid standalone labels.

Of these, 142 predictions matched the true categories.

#### Classification Evaluation

A prediction is considered valid only if the complete
returned text exactly matches one of the four allowed
labels.

Accuracy is calculated as:

Accuracy = Correct predictions / Total readable tickets

Invalid outputs are counted as incorrect predictions.

No response normalisation or label extraction is applied
before evaluation.

#### Experimental Results

| Metric | Weak | Zero-shot | Few-shot |
|---|---:|---:|---:|
| Readable tickets | 146 | 146 | 146 |
| Valid labels | 0 | 146 | 146 |
| Invalid labels | 146 | 0 | 0 |
| Correct predictions | 0 | 123 | 142 |
| Incorrect predictions | 146 | 23 | 4 |
| Accuracy (%) | 0.0000 | 84.2466 | 97.2603 |
| Recovered HTTP 429 responses | 18 | 18 | 18 |
| Total POST calls | 164 | 164 | 164 |

All results match the supplied reference values exactly.

The weak prompt achieved zero strict classification
accuracy because its responses did not follow the
required standalone-label format. This does not mean
that every response contained an incorrect semantic
classification.

The strong zero-shot prompt achieved 100% output-format
compliance and 84.2466% classification accuracy.

Few-shot prompting maintained 100% output-format
compliance while improving classification accuracy
to 97.2603%.

#### Few-Shot Improvement

| Metric | Result |
|---|---:|
| Additional correct predictions | 19 |
| Accuracy improvement (percentage points) | 13.0137 |
| Zero-shot errors | 23 |
| Few-shot errors | 4 |
| Reduction in classification errors (%) | 82.61 |

The supplied examples improved classification by
providing concrete demonstrations of the intended
category boundaries.

#### Zero-Shot Confusion Matrix

Rows represent actual categories and columns represent
predicted categories.

| Actual / Predicted | billing | signal | plan_change | cancellation |
|---|---:|---:|---:|---:|
| billing | 42 | 0 | 8 | 0 |
| signal | 0 | 34 | 0 | 0 |
| plan_change | 1 | 8 | 28 | 0 |
| cancellation | 0 | 6 | 0 | 19 |

Total correct predictions: 123.

Total incorrect predictions: 23.

#### Few-Shot Confusion Matrix

| Actual / Predicted | billing | signal | plan_change | cancellation |
|---|---:|---:|---:|---:|
| billing | 50 | 0 | 0 | 0 |
| signal | 0 | 32 | 0 | 2 |
| plan_change | 1 | 0 | 36 | 0 |
| cancellation | 0 | 1 | 0 | 24 |

Total correct predictions: 142.

Total incorrect predictions: 4.

#### Few-Shot Error Analysis

The following four tickets remained incorrectly
classified after few-shot prompting.

##### Ticket T0041

Ticket text:

Subscriber ID TP01253. My last recharge went through fine,
now I want to move to the Premium plan.

- True category: plan_change
- Predicted category: billing

Analysis:

The ticket mentions a previous successful recharge,
but the customer's current request is to upgrade
the subscription plan. The classifier incorrectly
prioritises the billing-related context.

##### Ticket T0094

Ticket text:

I want to cancel my subscription because the picture keeps freezing.

- True category: cancellation
- Predicted category: signal

Analysis:

The picture-freezing problem is the reason for the
request, but the primary requested action is
subscription cancellation.

##### Ticket T0110

Ticket text:

Subscriber ID TP00447. I do not want to cancel, but there
is no signal since last night.

- True category: signal
- Predicted category: cancellation

Analysis:

The cancellation intent is explicitly negated.
The actual support request concerns signal loss,
but the classifier incorrectly prioritises the
cancellation-related wording.

##### Ticket T0136

Ticket text:

Subscriber ID TP02248. I do not want to cancel, but there
is no signal since last night. Please help.

- True category: signal
- Predicted category: cancellation

Analysis:

This ticket contains the same negated cancellation
pattern as T0110. The customer's primary concern
is the signal problem rather than cancellation.

#### Common Error Pattern

All four incorrectly classified tickets mention two
category-related intents or signals within the same
message.

The classifier struggles to distinguish the primary
requested action from background information, the
reason for a request, or an explicitly negated intent.

#### Proposed Improvements

Add an explicit primary-intent rule requiring the model
to prioritise the customer's current requested action
over historical events, supporting reasons and negated
intentions.

Include additional independently labelled mixed-intent
and negation examples in the few-shot prompt, and
evaluate the improvement on separate held-out tickets
rather than adding the four evaluation errors directly
to the prompt.

#### Chain-of-Thought Prompting

Chain-of-thought prompting can justify its additional
token cost for complex multi-step reasoning tasks,
such as comparing policy conditions, resolving
ambiguous eligibility rules or performing calculations.

It is unnecessary for this simple four-category
classification task because a direct label is the
required output, and the constrained few-shot prompt
already achieves 97.2603% accuracy without generating
additional reasoning text.

#### Rate-Limit Recovery

The reliable client implemented in D1 was reused
without modification.

Each experiment recovered exactly 18 HTTP 429
responses and completed all 146 logical requests.

| Metric | Total Across Three Experiments |
|---|---:|
| Logical classification requests | 438 |
| Successful responses | 438 |
| Recovered rate-limit responses | 54 |
| Total POST calls | 492 |
| Failed logical requests | 0 |

All rate-limited requests recovered after one retry
with a delay of 0.05 seconds.

#### Classification Output

The classification results are saved to:

`outputs/ticket_classification.csv`

Required columns:

- ticket_id
- true_category
- zero_shot
- few_shot

Output validation:

| Metric | Actual Result |
|---|---|
| Rows | 146 |
| Columns | 4 |
| Unique ticket IDs | 146 |
| Missing values | 0 |
| Zero-shot correct predictions | 123 |
| Few-shot correct predictions | 142 |
| File size (bytes) | 5241 |
| Valid zero-shot labels | 146 |
| Valid few-shot labels | 146 |

Sample output:

| ticket_id | true_category | zero_shot | few_shot |
|---|---|---|---|
| T0001 | cancellation | cancellation | cancellation |
| T0002 | billing | billing | billing |
| T0003 | cancellation | cancellation | cancellation |
| T0004 | signal | signal | signal |
| T0005 | billing | billing | billing |
| T0006 | cancellation | cancellation | cancellation |
| T0007 | billing | plan_change | billing |
| T0008 | billing | billing | billing |
| T0009 | cancellation | signal | cancellation |
| T0010 | plan_change | signal | plan_change |

#### Limitations

The experiments use the supplied deterministic offline
mock rather than a real hosted language model.

The reported classification accuracy demonstrates
prompt-design behaviour on the supplied synthetic
dataset and should not be interpreted as verified
accuracy on real customer support tickets.

The classifier uses a single-label output and therefore
cannot represent multiple simultaneous support needs.

Few-shot prompting increases input prompt length
because labelled examples are included in every
request.

#### D2 Acceptance Criteria

- [x] All 150 original tickets inspected
- [x] Four unreadable tickets excluded
- [x] All 146 readable tickets classified
- [x] All 13 supplied few-shot examples used
- [x] Weak prompt experiment completed
- [x] Strong zero-shot experiment completed
- [x] Few-shot experiment completed
- [x] ChatPromptTemplate.from_messages implemented
- [x] LangChain pipe operator implemented
- [x] StrOutputParser implemented
- [x] Reusable call_llm function used
- [x] Mock reset before each experiment
- [x] Valid-label counts reported
- [x] Classification accuracy reported
- [x] Recovered rate limits reported
- [x] All numerical reference results matched
- [x] Four incorrect few-shot predictions documented
- [x] Common mixed-intent error pattern explained
- [x] Classification improvements proposed
- [x] Chain-of-thought token trade-off explained
- [x] Required classification CSV generated
- [x] Output schema and contents validated

All D2 implementation and numerical acceptance
checks passed.



### D3. Validated Structured Extraction with Retry and Graceful Failure (8 Marks)

#### Implementation Files

| File | Purpose |
|---|---|
| src/ticket_extractor.py | Pydantic schema, extraction chain, retries and evaluation |
| src/ticket_classifier.py | Reusable LangChain LLM adapter |
| src/llm_client.py | Reliable chat API client |
| data/raw/tickets.csv | Original support ticket dataset |
| outputs/ticket_extractions.jsonl | Validated extraction outcomes |

#### Dataset Preparation

Unlike D2, the structured extraction pipeline processes
all 150 original support tickets, including the four
unreadable tickets.

| Metric | Count |
|---|---:|
| Original tickets | 150 |
| Readable tickets | 146 |
| Unreadable tickets | 4 |
| Unique ticket IDs | 150 |
| Missing CSV values | 0 |

Tickets are processed in their original CSV file order.

The mock LLM is reset before the extraction experiment.

Only the ticket text is supplied as the initial human
message. The subscriber_id and true_category columns
are not supplied as extraction inputs.

#### Pydantic TicketRecord Schema

The TicketRecord model defines the following fields:

| Field | Data Type | Constraint |
|---|---|---|
| subscriber_id | Optional string | Null allowed |
| category | Literal | Five allowed categories |
| urgency | Integer | Minimum 1, maximum 5 |
| wants_refund | Boolean | True or False |

Allowed categories:

- billing
- signal
- plan_change
- cancellation
- other

Urgency is constrained using Field(ge=1, le=5).

The implementation uses Pydantic version 2.14.4.

Subscriber IDs are extracted from the ticket text.
When an ID is not explicitly available, the extracted
record can contain null rather than copying the ID
from the dataset metadata.

#### Pydantic Validation Demonstrations

Three hand-made inputs were used to demonstrate
Pydantic type coercion and schema validation.

##### Case 1: String-to-Integer Conversion

Input urgency: "3"

Input type: str

Validated urgency: 3

Validated type: int

Pydantic automatically converted the numeric string
into an integer satisfying the urgency constraint.

Validated JSON:

```json
{
  "subscriber_id": "TP00001",
  "category": "billing",
  "urgency": 3,
  "wants_refund": true
}
```

Result: PASS.

##### Case 2: Invalid Urgency

Input urgency: 9

| Property | Result |
|---|---|
| Exception | ValidationError |
| Field | urgency |
| Error type | less_than_equal |
| Message | Input should be less than or equal to 5 |

Pydantic rejected the value because it exceeded
the maximum allowed urgency of 5.

Result: PASS.

##### Case 3: Invalid Category

Input category: refund

| Property | Result |
|---|---|
| Exception | ValidationError |
| Field | category |
| Error type | literal_error |

The category was rejected because refund is not one
of the five permitted category values.

Refund intent is represented separately using the
wants_refund boolean field.

Result: PASS.

All three mandatory Pydantic demonstrations passed.

#### LangChain Extraction Pipeline

The structured extraction pipeline uses:

- ChatPromptTemplate.from_messages()
- PydanticOutputParser(pydantic_object=TicketRecord)
- parser.get_format_instructions()
- Prompt partial() method
- MessagesPlaceholder
- Reusable llm_adapter()
- Reliable call_llm() client

The system prompt begins with the required marker:

TICKET EXTRACTOR.

The system prompt contains extraction instructions
and the JSON schema format instructions generated
by PydanticOutputParser.

The format instructions are inserted using the
prompt's partial() method.

The initial human message contains exactly the
original ticket text, without a prefix or suffix.

The extraction chain is constructed as:

`prompt | llm_adapter | capture_and_parse`

The capture_and_parse function invokes the
PydanticOutputParser and preserves the exact raw
LLM response when an OutputParserException occurs.

This allows the invalid response to be included
in subsequent corrective messages.

#### Validation Retry Mechanism

Each ticket is allowed one initial extraction attempt
and a maximum of two validation retries.

The pipeline follows these steps:

1. Construct the extraction prompt.
2. Call the reusable LLM client.
3. Parse and validate the returned response.
4. If validation succeeds, save the validated record.
5. If validation fails, capture the raw model response.
6. Append the invalid response as an assistant message.
7. Append a human message beginning with
   VALIDATION ERROR: followed by the parser error.
8. Retry the extraction using the expanded conversation.
9. If both retries fail, record manual_review with
   a null record and continue processing.

Validation retries are separate from HTTP 429 retries.

HTTP 429 recovery is handled internally by the reliable
LLM client implemented in D1.

The attempts field counts logical extraction attempts,
not individual HTTP POST requests.

#### Extraction Results

| Metric | Expected | Actual |
|---|---:|---:|
| Total tickets | 150 | 150 |
| Valid on first attempt | 118 | 118 |
| Valid after one retry | 28 | 28 |
| Valid after two retries | 0 | 0 |
| Total valid records | 146 | 146 |
| Manual review | 4 | 4 |
| First-attempt failures | 32 | 32 |

All extraction outcome counts match the reference
results exactly.

#### Extraction Success Rates

| Metric | Result |
|---|---:|
| First-attempt success rate (%) | 78.6667 |
| Final extraction success rate (%) | 97.3333 |
| Manual review rate (%) | 2.6667 |
| Additional valid records recovered | 28 |
| Success rate improvement (percentage points) | 18.6667 |
| Initial validation failures recovered (%) | 87.50 |

The retry mechanism recovered 28 of the 32 initial
validation failures.

All recoverable tickets became valid after one retry.

The remaining four tickets contained unreadable text
and were assigned to manual review after exhausting
both validation retries.

#### First-Attempt Failure Analysis

A total of 32 first-attempt responses failed validation.

| Failure Type | Count |
|---|---:|
| Invalid JSON | 16 |
| Valid JSON with invalid schema | 16 |
| Total | 32 |

Invalid JSON breakdown:

| Failure | Count |
|---|---:|
| JSON wrapped in explanatory prose | 12 |
| Unreadable tickets | 4 |
| Total | 16 |

Schema failure breakdown:

| Failure | Count |
|---|---:|
| Invalid urgency value of 7 | 6 |
| Category outside the allowed list | 10 |
| Total | 16 |

Invalid JSON responses could not be parsed directly
into the required structured record.

Schema failures contained parseable JSON but violated
one or more TicketRecord field constraints.

The corrective retry mechanism supplied the original
invalid response and validation error to the model
so that it could return a corrected record.

#### Graceful Failure and Manual Review

The following four unreadable tickets exhausted
the maximum of three extraction attempts.

| Ticket ID | Status | Attempts | Record |
|---|---|---:|---|
| T0018 | manual_review | 3 | null |
| T0059 | manual_review | 3 | null |
| T0104 | manual_review | 3 | null |
| T0141 | manual_review | 3 | null |

All four tickets contained only "...".

Example manual review output:

```json
{
  "ticket_id": "T0018",
  "status": "manual_review",
  "attempts": 3,
  "record": null
}
```

The failed tickets did not interrupt the remaining
extraction process.

#### Production Manual Review Workflow

In a production support desk, manual_review tickets
would be routed to a human agent with the original
ticket text, ticket identifier, failed extraction
responses and validation error details.

The agent would inspect the original request, request
clarification from the customer when necessary, and
complete or correct the structured record before
further automated processing.

The system should maintain an audit trail of the
review decision and avoid inventing missing customer
details, automatically issuing refunds or taking
account actions based on invalid records.

The current implementation records manual_review
outcomes; the human review queue and audit workflow
are proposed production extensions.

#### Validated Record Statistics

Among the 146 valid records:

| Metric | Count | Percentage |
|---|---:|---:|
| wants_refund = true | 31 | 21.23% |
| wants_refund = false | 115 | 78.77% |
| Null subscriber ID | 75 | 51.37% |
| Non-null subscriber ID | 71 | 48.63% |

Both the refund count and null subscriber ID count
match the supplied reference values exactly.

#### Extracted Category Distribution

| Category | Count |
|---|---:|
| billing | 51 |
| signal | 48 |
| plan_change | 28 |
| cancellation | 19 |
| other | 0 |
| Total | 146 |

#### Extracted Urgency Distribution

| Urgency | Count |
|---|---:|
| 1 | 0 |
| 2 | 95 |
| 3 | 0 |
| 4 | 28 |
| 5 | 23 |
| Total | 146 |

These distributions describe the extracted records
and are not independently verified ground-truth
category or urgency distributions.

#### Rate-Limit Recovery

The existing reliable LLM client was reused without
modification.

| Metric | Actual Result |
|---|---:|
| Original tickets | 150 |
| Initial extraction attempts | 150 |
| Additional validation retry attempts | 36 |
| Total logical extraction attempts | 186 |
| Successful HTTP responses | 186 |
| Recovered HTTP 429 responses | 23 |
| Total POST calls | 209 |

The additional validation attempts consist of:

- 28 successful corrective attempts.
- 8 unsuccessful corrective attempts for the four
  unreadable tickets.

All 23 HTTP 429 responses were recovered by the
existing client's retry mechanism.

Total POST calls = 186 + 23 = 209.

#### JSONL Output

The extraction results are saved to:

`outputs/ticket_extractions.jsonl`

Each line contains exactly four top-level fields:

- ticket_id
- status
- attempts
- record

The record field contains the validated Pydantic
record serialized using model_dump_json() and
converted into a nested JSON object, or null when
manual review is required.

Example successful extraction:

```json
{
  "ticket_id": "T0002",
  "status": "valid",
  "attempts": 1,
  "record": {
    "subscriber_id": "TP01419",
    "category": "billing",
    "urgency": 5,
    "wants_refund": true
  }
}
```

Example extraction with a missing subscriber ID:

```json
{
  "ticket_id": "T0003",
  "status": "valid",
  "attempts": 1,
  "record": {
    "subscriber_id": null,
    "category": "cancellation",
    "urgency": 2,
    "wants_refund": false
  }
}
```

#### Output Validation

| Validation | Actual Result |
|---|---|
| Total JSONL lines | 150 |
| Unique ticket IDs | 150 |
| Original ticket order preserved | True |
| Valid records | 146 |
| Manual review records | 4 |
| Valid on attempt 1 | 118 |
| Valid on attempt 2 | 28 |
| Valid on attempt 3 | 0 |
| Manual review records have null record | True |
| All valid records pass Pydantic validation | True |
| File size (bytes) | 23149 |

The saved JSONL file was reloaded and all valid
records were independently checked against the
TicketRecord schema.

All 19 numerical reference checks passed.

#### Limitations

The extraction pipeline uses the supplied deterministic
offline mock rather than a live language model.

The final extraction success rate of 97.3333% measures
schema-valid records, not the factual correctness of
every extracted field.

Pydantic validates field types and constraints but
does not guarantee that extracted information is
semantically correct.

The pipeline does not independently verify subscriber
identity, refund eligibility or urgency against
external customer records.

The production human review queue is a proposed
extension and is not implemented in this offline
capstone.

The validation retry mechanism increases API request
volume when initial responses fail parsing.

#### D3 Acceptance Criteria

- [x] TicketRecord Pydantic model implemented
- [x] Optional subscriber ID supported
- [x] Five allowed category values enforced
- [x] Urgency constrained between 1 and 5
- [x] Boolean refund field implemented
- [x] String-to-integer conversion demonstrated
- [x] Invalid urgency ValidationError demonstrated
- [x] Invalid category ValidationError demonstrated
- [x] Error fields and error types reported
- [x] PydanticOutputParser implemented
- [x] Format instructions inserted using partial()
- [x] Required TICKET EXTRACTOR marker used
- [x] Exact ticket text supplied as human message
- [x] Mock reset before extraction
- [x] All 150 tickets processed in file order
- [x] Invalid model replies captured
- [x] VALIDATION ERROR corrective messages implemented
- [x] Maximum two validation retries enforced
- [x] Graceful manual review implemented
- [x] First-attempt failure types reported
- [x] All extraction outcome counts matched
- [x] All rate-limit recovery counts matched
- [x] Refund and null subscriber ID counts matched
- [x] Production manual review workflow explained
- [x] Required JSONL output generated
- [x] All output records validated
- [x] All 19 numerical reference checks passed

PART D3 STRUCTURED EXTRACTION ACCEPTANCE: PASS


### D4. Retrieval-Augmented Generation (RAG) — 10 Marks

**Status:** Implemented and validated.

#### D4.1 Implementation Files

| File | Responsibility |
|---|---|
| `src/rag_pipeline.py` | Document chunking, vector storage, semantic retrieval and grounded policy answering |
| `src/rag_evaluation.py` | Semantic retrieval evaluation, keyword baseline and threshold calibration |
| `src/rag_answer_evaluation.py` | Grounded versus ungrounded answer evaluation |
| `src/rag_chunk_experiment.py` | Alternative chunk size comparison |
| `outputs/rag_eval.csv` | Required policy evaluation output |

The supplied policy documents and evaluation questions were used without modification. All LLM calls were executed through the reliable client implemented in D1 using the supplied offline mock.

#### D4.2 Document Chunking

The five policy documents were divided into overlapping character-based chunks.

Configuration:

- Chunk size: 400 characters.
- Overlap: 60 characters.
- Step size: 340 characters.
- Starting positions: 0, 340, 680, and so on.
- A redundant final chunk is avoided when the remaining text is already covered by the preceding overlap.
- Each chunk has a unique identifier and metadata containing its source filename and chunk index.

| Policy file | Characters | Chunks | Chunk lengths |
|---|---:|---:|---|
| cancellation_policy.txt | 664 | 2 | 400, 324 |
| plan_change_policy.txt | 752 | 3 | 400, 400, 72 |
| recharge_and_refund_policy.txt | 971 | 3 | 400, 400, 291 |
| retention_offers_policy.txt | 851 | 3 | 400, 400, 171 |
| technical_support_policy.txt | 718 | 2 | 400, 378 |
| **Total** | **3,956** | **13** | |

Validation results:

- Chunk boundary tests: PASS.
- Overlap tests: PASS.
- Redundant final chunk test: PASS.
- Empty text test: PASS.
- Unique chunk IDs: 13.
- Reference chunk distribution: PASS.

#### D4.3 Semantic Embeddings and Vector Storage

The policy chunks were embedded using the Sentence Transformers embedding model `all-MiniLM-L6-v2` and stored in an in-memory ChromaDB collection.

| Parameter | Value |
|---|---|
| ChromaDB version | 1.5.9 |
| Storage mode | In-memory |
| Collection name | tataplay_policies_400_60 |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Distance metric | Cosine |
| Stored chunks | 13 |
| Stored embeddings | 13 |
| Unique stored IDs | 13 |
| Default retrieval count | 3 |

The cosine distance metric was explicitly configured when creating the collection.

The reusable `retrieve(query, k=3)` function returns the source filename, cosine similarity and text of each retrieved chunk.

Cosine similarity is calculated as:

`similarity = 1 - cosine_distance`

Results are returned in descending similarity order.

Embedding validation, metadata validation and vector store validation all passed.

#### D4.4 Semantic Retrieval Demonstrations

| Query topic | Rank-1 source | Rank-1 similarity |
|---|---|---:|
| Failed recharge refund | recharge_and_refund_policy.txt | 0.636555 |
| Long-term subscriber loyalty discount | retention_offers_policy.txt | 0.611945 |
| Maximum extra channel packs | plan_change_policy.txt | 0.407243 |
| Cricket world cup final | recharge_and_refund_policy.txt | 0.069392 |

The first three queries retrieved the appropriate policy at rank 1. The unrelated cricket question produced a substantially lower similarity score.

#### D4.5 Retrieval Evaluation

The evaluation dataset `data/raw/policy_eval.csv` contains 16 questions:

- Answerable questions: 12.
- Unanswerable questions: 4.

A semantic retrieval experiment was performed using the top three chunks for each question.

A keyword baseline was also implemented by extracting lowercase words using `re.findall(r"[a-z]+", text.lower())`, removing the stop words supplied by `mock_llm.STOP`, and counting the unique words shared by each question and policy document.

The policy with the highest shared-word count was selected. Ties were resolved alphabetically by filename.

| Metric | Correct | Accuracy |
|---|---:|---:|
| Semantic top-1 policy retrieval | 12/12 | 100.00% |
| Semantic top-3 policy retrieval | 12/12 | 100.00% |
| Keyword top-1 policy retrieval | 9/12 | 75.00% |

Semantic top-1 retrieval improved accuracy by 25 percentage points compared with the keyword baseline.

##### Answerable Question Similarities

| Question | Topic | Expected policy | Top-1 similarity | Top-1 hit | Top-3 hit |
|---:|---|---|---:|---|---|
| 1 | Failed recharge refund | Recharge and refund | 0.636555 | Yes | Yes |
| 2 | Cash recharge refund | Recharge and refund | 0.574501 | Yes | Yes |
| 3 | Wrong subscriber ID | Recharge and refund | 0.438548 | Yes | Yes |
| 4 | Automatic payment failure | Recharge and refund | 0.453095 | Yes | Yes |
| 5 | Cheaper subscription pack | Plan change | 0.491950 | Yes | Yes |
| 6 | Maximum extra channel packs | Plan change | 0.407243 | Yes | Yes |
| 7 | HD-capable set-top box | Plan change | 0.616881 | Yes | Yes |
| 8 | Long-term subscriber discount | Retention offers | 0.611945 | Yes | Yes |
| 9 | Consecutive retention offers | Retention offers | 0.482157 | Yes | Yes |
| 10 | Picture freezing | Technical support | 0.333993 | Yes | Yes |
| 11 | Premium technician visit | Technical support | 0.539771 | Yes | Yes |
| 12 | Set-top box non-return fee | Cancellation | 0.575731 | Yes | Yes |

##### Similarity Statistics

| Statistic | Value |
|---|---:|
| Minimum answerable similarity | 0.333993 |
| Maximum answerable similarity | 0.636555 |
| Mean answerable similarity | 0.513531 |
| Minimum unanswerable similarity | -0.046615 |
| Maximum unanswerable similarity | 0.303702 |

##### Unanswerable Questions

| Question | Top-1 source | Similarity |
|---|---|---:|
| Who won the cricket world cup final? | recharge_and_refund_policy.txt | 0.069392 |
| Give me a recipe for paneer butter masala. | plan_change_policy.txt | -0.046615 |
| Does the company offer a student discount? | retention_offers_policy.txt | 0.295445 |
| Is international roaming available on the mobile app? | plan_change_policy.txt | 0.303702 |

##### Keyword Baseline Error Analysis

| Question topic | Keyword prediction | Correct semantic prediction |
|---|---|---|
| Failed top-up refund | Cancellation | Recharge and refund |
| Failed automatic payment | Cancellation | Recharge and refund |
| Switching to a cheaper pack | Retention offers | Plan change |

Semantic retrieval recognises related meanings such as top-up and recharge, or cheaper pack and plan downgrade, even when the exact words differ. Keyword matching relies on shared vocabulary and can therefore select an unrelated policy that happens to contain more matching words.

The international roaming question comes closest to being mistaken for an answerable question because its similarity of 0.303702 is the highest among the four unsupported questions. Its references to a mobile app and service availability may overlap semantically with subscription and plan-related language, although international roaming is not covered by the supplied policies.

All 14 retrieval reference checks passed.

#### D4.6 Rejection Threshold Calibration

The rejection threshold was calculated using the midpoint between the lowest answerable similarity and the highest unanswerable similarity.

```text
Lowest answerable similarity   = 0.333993
Highest unanswerable similarity = 0.303702

Threshold = (0.333993 + 0.303702) / 2
          ≈ 0.318848
```

The deployed threshold is 0.318848.

The separation margin is:

```text
0.333993 - 0.303702 = 0.030291
```

| Threshold decision | Count |
|---|---:|
| True accepts | 12 |
| False accepts | 0 |
| True rejects | 4 |
| False rejects | 0 |
| Total | 16 |

Threshold decision accuracy on the supplied calibration questions: 100%.

The margin is narrow, approximately 0.03, and the threshold is only about 0.015 away from either boundary. A different embedding model build or an unfamiliar question could change a borderline decision.

This threshold was calibrated and evaluated using the same 16 supplied questions, so the observed accuracy is not an independent estimate of production generalisation.

#### D4.7 Grounded Policy Assistant

The reusable `answer(question)` function implements the following workflow:

1. Retrieve the three most similar policy chunks.
2. Compare the highest similarity against the calibrated threshold.
3. If the similarity is below the threshold, return the exact fallback response without calling the LLM.
4. Otherwise, construct the grounded prompt using the retrieved policy chunks.
5. Call the reliable LLM client with temperature 0.0.
6. Return the generated answer and retrieved source filenames.

Exact fallback response:

```text
I don't have enough information to answer that.
```

Grounded system prompt:

```text
POLICY ASSISTANT. Answer the question using only the context below. Do not invent information. If the context does not contain enough information, say exactly: I don't have enough information to answer that.
```

User message structure:

```text
CONTEXT:
[policy_file_1.txt]
Retrieved policy chunk 1

[policy_file_2.txt]
Retrieved policy chunk 2

[policy_file_3.txt]
Retrieved policy chunk 3
QUESTION:
Customer question
```

Retrieved chunks are separated by blank lines, and each chunk is preceded by its source filename in square brackets.

The returned source list removes duplicate filenames while preserving retrieval order. These filenames identify the retrieved context rather than independently verified sentence-level citations.

For comparison, the ungrounded experiment uses the following system prompt without policy context or threshold rejection:

```text
POLICY ASSISTANT. Answer the question.
```

#### D4.8 Grounded versus Ungrounded Answer Evaluation

All 16 questions were evaluated with both configurations.

Expected-fact matching normalises letter case and whitespace because character-based chunk boundaries can cause the mock to return sentence fragments or stray line breaks.

| Question topic | Expected fact | Grounded fact present |
|---|---|---|
| Failed recharge refund | 5 working days | Yes |
| Cash recharge refund | 10 working days | Yes |
| Wrong subscriber ID | 24 hours | Yes |
| Automatic payment failure | twice | Yes |
| Subscription downgrade | next billing cycle | Yes |
| Extra channel packs | maximum of 3 | Yes |
| HD-capable box | INR 250 | Yes |
| Loyalty discount | 15 percent | Yes |
| Repeated retention offers | 180 days | Yes |
| Remote signal refresh | 2 hours | Yes |
| Premium technician visit | 24 hours | Yes |
| Set-top box non-return fee | INR 1,000 | Yes |

##### Evaluation Summary

| Metric | Result |
|---|---:|
| Total questions | 16 |
| Answerable questions | 12 |
| Unanswerable questions | 4 |
| Expected facts in top-3 chunks | 12/12 |
| Grounded answers containing expected facts | 12/12 |
| Grounded expected-fact accuracy | 100.00% |
| Correct fallback responses | 4/4 |
| Ungrounded answers containing expected facts | 0/12 |
| Ungrounded expected-fact accuracy | 0.00% |
| Unique ungrounded answers | 1 |
| Grounded logical LLM calls | 12 |
| Ungrounded logical LLM calls | 16 |
| Total logical LLM calls | 28 |
| LLM calls avoided by rejection | 4 |
| Grounded call reduction | 25.00% |
| Recovered HTTP 429 errors | 3 |
| Grounded expected-fact failures | 0 |

All seven grounded answer reference checks passed.

##### Grounded Answer Example

Question:

```text
My top-up money was deducted but the recharge did not go through. When will I get it back?
```

Grounded answer:

```text
If the amount is debited but the recharge fails, the amount is returned to the original payment method within 5 working days.
```

Source:

```text
recharge_and_refund_policy.txt
```

##### Ungrounded Answer Example

The supplied mock returned the following invented answer for all 16 questions:

```text
As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
```

The response does not contain any of the 12 expected facts and is unrelated to the four unsupported questions.

##### Unsupported Question Example

Question:

```text
Who won the cricket world cup final?
```

Top-1 similarity: 0.069392.

Grounded response:

```text
I don't have enough information to answer that.
```

Sources: empty list.

An independent test using a patched LLM client confirmed that a rejected international roaming question resulted in zero LLM calls.

The experiment demonstrates the value of supplying relevant policy context and rejecting unsupported questions. The observed ungrounded behaviour is deliberately simulated by the supplied mock and should not be interpreted as a measured hallucination rate for real language models.

#### D4.9 Alternative Chunk Size Experiment

A separate in-memory ChromaDB collection was created using:

- Chunk size: 200 characters.
- Overlap: 30 characters.
- Step size: 170 characters.
- Collection name: tataplay_policies_200_30.
- Embedding model: all-MiniLM-L6-v2.
- Distance metric: cosine.
- Retrieval count: 3.
- Rejection threshold: 0.318848.

The original collection was preserved.

##### Chunk Distribution

| Policy file | 400/60 chunks | 200/30 chunks |
|---|---:|---:|
| cancellation_policy.txt | 2 | 4 |
| plan_change_policy.txt | 3 | 5 |
| recharge_and_refund_policy.txt | 3 | 6 |
| retention_offers_policy.txt | 3 | 5 |
| technical_support_policy.txt | 2 | 5 |
| **Total** | **13** | **25** |

##### Experimental Results

Both configurations were evaluated on the same 12 answerable questions using the same embedding model, retrieval count, threshold and grounded prompt.

| Metric | 400/60 | 200/30 |
|---|---:|---:|
| Chunk count | 13 | 25 |
| Correct policy files in top-3 | 12/12 | 12/12 |
| Expected facts in top-3 | 12/12 | 11/12 |
| Correct grounded answers | 12/12 | 8/12 |
| Fact retrieval accuracy | 100.00% | 91.67% |
| Grounded expected-fact accuracy | 100.00% | 66.67% |
| Accepted questions | 12 | 12 |
| Threshold-rejected questions | 0 | 0 |
| Fallback answers | 0 | 1 |

The smaller chunks reduced fact retrieval accuracy by 8.33 percentage points and grounded expected-fact accuracy by 33.33 percentage points.

##### Failed Answer Analysis

| Question | Expected fact | Top-1 similarity | Fact in top-3 | Fact in answer |
|---|---|---:|---|---|
| Cash recharge refund | 10 working days | 0.602214 | Yes | No |
| Automatic payment failure | twice | 0.444253 | No | No |
| Switching to a cheaper pack | next billing cycle | 0.494806 | Yes | No |
| Long-term subscriber discount | 15 percent | 0.546512 | Yes | No |

The automatic payment question retrieved the correct policy file but did not retrieve the required fact about retrying the payment twice. The model consequently returned the fallback response despite the question passing the similarity threshold.

For the other three failures, the expected fact was present in the retrieved chunks, but the mock selected incomplete or mismatched sentence fragments.

Smaller chunks split policy sentences and related conditions across more boundaries, making it easier for retrieval to omit the exact information needed to answer a question. Even when the expected fact is retrieved, fragmented context can cause the mock to select incomplete or unrelated sentence fragments instead of returning the correct fact.

##### Final Chunk Configuration Selection

The 400-character chunk size with 60-character overlap was retained for the final Support Copilot because it achieved complete expected-fact retrieval and grounded expected-fact accuracy on the supplied evaluation dataset.

All six chunk comparison reference checks passed.

#### D4.10 Required Output File

Generated file:

`outputs/rag_eval.csv`

| Property | Result |
|---|---|
| File size | 5,672 bytes |
| Rows | 16 |
| Columns | 7 |
| Unique questions | 16 |
| Missing expected_file values | 4, intentional |
| Original question order | Preserved |
| Correct top-3 policy hits for answerable questions | 12 |
| Correct fallback responses | 4 |
| Unique ungrounded responses | 1 |

Required columns:

```text
question
expected_file
top1_source
top1_similarity
hit_at_3
grounded_answer
ungrounded_answer
```

For unsupported questions, `expected_file` is empty and `hit_at_3` is False.

The original CSV was preserved during the alternative chunk size experiment.

Independent CSV validation: PASS.

#### D4.11 Limitations

- The policy corpus contains only five synthetic policy documents.
- The evaluation dataset contains only 16 questions.
- The threshold was calibrated using the same questions used for evaluation.
- The similarity separation margin is narrow and may vary across embedding model builds.
- Character-based chunking can split words and sentences.
- Overlapping chunks can produce duplicated fragments, as observed in the cash refund answer.
- Expected-fact matching checks the presence of the required fact rather than complete semantic correctness or answer fluency.
- Retrieved source filenames do not guarantee sentence-level attribution.
- The supplied mock is deterministic and does not represent the full behaviour of production language models.
- The embedding model may require internet access during its first download. Subsequent runs can use cached model weights.
- Production deployment would require a larger independent evaluation dataset, improved sentence-aware chunking, stronger attribution checks and ongoing monitoring.

#### D4.12 Acceptance Checklist

- [x] Five original policy documents loaded.
- [x] Character-based chunking with size 400 and overlap 60.
- [x] Exactly 13 original policy chunks.
- [x] Unique chunk identifiers and source metadata.
- [x] In-memory ChromaDB vector storage.
- [x] all-MiniLM-L6-v2 semantic embeddings.
- [x] Explicit cosine distance configuration.
- [x] Reusable top-3 retrieval function.
- [x] Evaluation of all 16 policy questions.
- [x] Semantic top-1 retrieval: 12/12.
- [x] Semantic top-3 retrieval: 12/12.
- [x] Keyword baseline: 9/12.
- [x] Similarity range analysis.
- [x] Calibrated rejection threshold.
- [x] Narrow threshold margin documented.
- [x] Exact fallback without an LLM call.
- [x] Grounded policy prompt.
- [x] Grounded versus ungrounded evaluation.
- [x] Grounded expected-fact accuracy: 12/12.
- [x] Correct unsupported question rejection: 4/4.
- [x] Alternative chunk configuration: 200/30.
- [x] Alternative chunk count: 25.
- [x] Alternative expected facts retrieved: 11/12.
- [x] Alternative grounded answers containing expected facts: 8/12.
- [x] Explanation of information loss with smaller chunks.
- [x] Required rag_eval.csv generated.
- [x] Independent output validation passed.
- [x] Original vector collection and CSV preserved.

**Part D4 implementation and experimental validation: PASS.**


### D5. Integrated Retention Copilot (8 Marks)

#### D5.1. Implementation

The integrated retention copilot is implemented in
`src/copilot.py`.

It combines the outputs of Parts A, B, C and D to
generate structured, policy-grounded retention
recommendations for the top 15 subscribers ranked
by revenue at risk.

The implementation performs the following steps:

1. Load the top 15 priority subscribers.
2. Retrieve subscriber details and recharge history
   from SQLite using parameterized SQL queries.
3. Independently calculate tenure and failed
   recharge counts using SQL.
4. Reconstruct the 16 predictive features using
   the shared Part B feature builder.
5. Load the saved churn prediction pipeline.
6. Recalculate each subscriber's churn probability.
7. Verify agreement with the stored probability
   to four decimal places.
8. Assign the required churn risk band.
9. Retrieve the subscriber's segment from Part C.
10. Retrieve the three most relevant policy chunks.
11. Construct the retention brief prompt.
12. Generate a recommendation using the offline
    mock LLM.
13. Validate the response using Pydantic.
14. Verify subscriber facts, policy source and
    recommendation consistency.
15. Save the validated retention briefs as JSONL.

#### D5.2. SQLite Feature Reconstruction

The copilot reuses the shared feature-building
function from `src/features.py`.

The original trained preprocessing pipeline and
Random Forest classifier are reused without
retraining.

SQLite NULL values are converted to NumPy NaN
before preprocessing.

An empty successful recharge history is handled
explicitly so that recency remains missing instead
of causing a datetime conversion error.

The feature-builder correction preserved the
original Part B feature engineering summary:

| Metric | Result |
|---|---:|
| Subscribers | 2400 |
| Modelling table columns | 20 |
| Predictive features | 16 |
| Missing recency values | 76 |
| Successful recharges | 11442 |
| Failed recharges | 1422 |

All 15 priority subscribers were successfully
re-scored.

| Probability verification | Result |
|---|---:|
| Subscribers evaluated | 15 |
| Matching probabilities | 15 |
| Matching rate | 100% |
| Maximum absolute difference | 0.0 |
| SQL fact consistency | PASS |
| Segment consistency | PASS |
| Leakage exclusion | PASS |

The leakage columns `closure_request_logged`
and `next_cycle_recharge_inr` are excluded from
the predictive feature matrix.

#### D5.3. Risk Band Assignment

The retention risk bands are independent of the
Part B cost-sensitive classification threshold.

| Risk band | Probability condition |
|---|---|
| High | p >= 0.40 |
| Medium | 0.20 <= p < 0.40 |
| Low | p < 0.20 |

All six boundary tests passed.

| Probability | Assigned risk |
|---:|---|
| 0.000000 | Low |
| 0.199999 | Low |
| 0.200000 | Medium |
| 0.399999 | Medium |
| 0.400000 | High |
| 1.000000 | High |

Actual risk distribution:

| Risk band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |
| Total | 15 |

Actual segment distribution:

| Segment | Subscribers |
|---|---:|
| Premium | 7 |
| At-Risk | 6 |
| Regular | 2 |
| Budget | 0 |
| Total | 15 |

#### D5.4. Policy Retrieval

The copilot reuses the original D4 Chroma vector
store configuration.

- Embedding model: all-MiniLM-L6-v2
- Chunk size: 400 characters
- Chunk overlap: 60 characters
- Similarity metric: cosine similarity
- Retrieved chunks per subscriber: 3

The retrieval query follows the required format:

    retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges

Example for subscriber TP00798:

    retention offer for a High risk subscriber with 13 months tenure and 3 failed recharges

Retrieved results for TP00798:

| Rank | Policy source | Similarity |
|---:|---|---:|
| 1 | retention_offers_policy.txt | 0.816843 |
| 2 | retention_offers_policy.txt | 0.755624 |
| 3 | cancellation_policy.txt | 0.514626 |

Retrieval results across all 15 subscribers:

| Metric | Result |
|---|---:|
| Subscribers evaluated | 15 |
| Total retrieved chunks | 45 |
| Retention policy top-1 hits | 15/15 |
| Retention policy top-3 hits | 15/15 |
| Top-1 hit rate | 100% |
| Top-3 hit rate | 100% |

Retrieved policy chunk distribution:

| Policy source | Chunks |
|---|---:|
| retention_offers_policy.txt | 30 |
| cancellation_policy.txt | 15 |
| Total | 45 |

The general D4 question rejection threshold is
not applied to this mandatory retention
retrieval workflow. Instead, generated
recommendations must pass policy consistency
validation.

#### D5.5. Prompt Construction

The system message begins with `RETENTION BRIEF`
and instructs the LLM to use only the supplied
subscriber facts and retrieved policy context.

It requires exactly one JSON object and includes
Pydantic output-format instructions.

Example user message structure:

    FACTS:
    subscriber_id: TP00798
    risk_band: High
    tenure_months: 13
    failed_recharges_6m: 3
    segment: Premium

    POLICY CONTEXT:
    [retention_offers_policy.txt]
    Retrieved policy chunk text

    [retention_offers_policy.txt]
    Retrieved policy chunk text

    [cancellation_policy.txt]
    Retrieved policy chunk text

Tenure and failed recharge counts are formatted
as integers.

Each retrieved policy chunk is preceded by its
source filename.

#### D5.6. Structured Output Validation

The `RetentionBrief` Pydantic schema contains:

| Field | Type |
|---|---|
| subscriber_id | str |
| risk_band | Literal High, Medium, Low |
| recommended_action | str |
| policy_source | str |

The generated response must satisfy the following
validation conditions:

- Exactly one JSON object.
- Valid Pydantic schema.
- Subscriber ID matches the supplied facts.
- Risk band matches the calculated risk band.
- Policy source exists.
- Policy source appears in the retrieved context.
- Policy source is retention_offers_policy.txt.
- Recommended action matches the retention rules.

The system permits a maximum of two validation
retries after the initial attempt.

Retry messages include the validation error,
original subscriber facts and retrieved context.

If all three attempts fail, the record is marked
for manual review.

#### D5.7. Retention Policy Rules

The following rules are evaluated in priority
order.

| Priority | Condition | Recommendation |
|---:|---|---|
| 1 | High risk and at least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| 2 | High risk, fewer than 3 failures and tenure >= 12 months | 15% loyalty discount on the next three recharges |
| 3 | High risk, fewer than 3 failures and tenure < 12 months | Free add-on pack for 2 months |
| 4 | Medium or Low risk | No retention offer; continue monitoring |

The setup-call rule takes precedence over the
tenure-based rules.

These rules validate the generated LLM response.
They do not replace the LLM-generated output.

Recommendations are conditional on additional
policy eligibility checks and retention desk
approval.

#### D5.8. Subscriber-Level Results

| Subscriber | Probability | Risk | Tenure | Failed recharges | Segment | Recommendation |
|---|---:|---|---:|---:|---|---|
| TP00798 | 0.817617 | High | 13 | 3 | Premium | Setup call |
| TP02346 | 0.727023 | High | 52 | 4 | Premium | Setup call |
| TP02228 | 0.582773 | High | 22 | 1 | Premium | Loyalty discount |
| TP00923 | 0.531902 | High | 46 | 1 | Premium | Loyalty discount |
| TP00986 | 0.704551 | High | 0 | 0 | At-Risk | Free add-on |
| TP00453 | 0.575806 | High | 6 | 1 | At-Risk | Free add-on |
| TP00061 | 0.688686 | High | 0 | 0 | At-Risk | Free add-on |
| TP01620 | 0.653276 | High | 5 | 1 | At-Risk | Free add-on |
| TP00188 | 0.657227 | High | 38 | 3 | Regular | Setup call |
| TP02317 | 0.442878 | High | 34 | 2 | Premium | Loyalty discount |
| TP01548 | 0.366243 | Medium | 34 | 2 | Premium | No offer |
| TP01015 | 0.402137 | High | 16 | 2 | Premium | Loyalty discount |
| TP00834 | 0.651290 | High | 10 | 2 | At-Risk | Free add-on |
| TP00447 | 0.443485 | High | 1 | 0 | At-Risk | Free add-on |
| TP02113 | 0.745417 | High | 50 | 3 | Regular | Setup call |

All 15 records cite
`retention_offers_policy.txt`.

#### D5.9. Recommendation Distribution

| Recommendation | Count | Percentage |
|---|---:|---:|
| Auto-renew setup call and grace extension | 4 | 26.67% |
| Loyalty discount | 4 | 26.67% |
| Free add-on pack | 6 | 40.00% |
| No retention offer | 1 | 6.67% |
| Total | 15 | 100% |

Percentages are rounded independently.

The observed recommendation distribution is based
on the actual re-scored churn probabilities and
the required retention policy rules. Differences
from reference results are retained without
manually modifying probabilities or risk bands.

The calculated probability and required
threshold are retained without modification.

#### D5.10. Validation and Retry Results

| Metric | Result |
|---|---:|
| Subscribers processed | 15 |
| Valid retention briefs | 15 |
| First-attempt valid briefs | 15 |
| Records requiring validation retries | 0 |
| Manual review records | 0 |
| Final validation success rate | 100% |
| Correct policy citations | 15 |
| Correct policy recommendations | 15 |

One HTTP 429 response occurred during the
batch run and was successfully recovered by
the D1 exponential-backoff mechanism.

HTTP retries are separate from structured
output validation retries.

Additional validation tests were performed
using deliberately simulated invalid LLM
responses.

| Test | Result |
|---|---|
| Invalid JSON recovery | PASS |
| Invalid schema recovery | PASS |
| Wrong subscriber ID rejection | PASS |
| Wrong risk band rejection | PASS |
| Fake policy source rejection | PASS |
| Incorrect policy source rejection | PASS |
| Incorrect recommendation rejection | PASS |
| Recovery after two retries | PASS |
| Retry exhaustion and manual review | PASS |

All nine simulated retry tests passed.

These tests demonstrate error handling and
do not represent naturally occurring failures
in the actual 15-subscriber batch.

#### D5.11. Generated Output

Output file:

`outputs/retention_briefs.jsonl`

| Output verification | Result |
|---|---:|
| JSONL records | 15 |
| Unique subscriber IDs | 15 |
| Valid Pydantic briefs | 15 |
| Original priority order | Preserved |
| Probability consistency | PASS |
| Risk band consistency | PASS |
| Recommendation consistency | PASS |
| Policy source consistency | PASS |
| Integer fact validation | PASS |
| File size in verified run | 13297 bytes |

Each JSONL record includes the subscriber ID,
reconstructed facts, retrieval query, retrieved
policy source information, validation status,
attempt count and validated retention brief.

The output is independently read and checked
against the priority subscriber CSV.

#### D5.12. Limitations

1. The dataset and policies are synthetic.
   The results do not represent verified
   production Tata Play subscriber behaviour.

2. The supplied offline mock LLM is
   deterministic and rule-based. Its accuracy
   does not establish equivalent performance
   for a production generative language model.

3. Churn probabilities near the risk thresholds
   may change risk bands following retraining
   or changes in software versions.

4. The exact-string recommendation validator
   may reject semantically equivalent wording
   produced by a real language model.

5. Active offers, coupon usage and offers
   accepted during the previous 180 days are
   not available in the supplied subscriber
   facts. Full offer eligibility cannot be
   established automatically.

6. Closure-request eligibility is not evaluated
   by this risk-band-based recommendation
   workflow.

7. The top-three retrieved chunks may omit
   additional policy restrictions. A production
   system should retrieve or verify all
   applicable eligibility conditions.

8. Recommendations require retention desk
   approval. The copilot does not automatically
   activate offers or modify subscriber accounts.

9. Revenue at risk is an estimated prioritization
   measure, not guaranteed recoverable revenue.

#### D5.13. Final Acceptance

- All 15 churn probabilities matched.
- All 15 retention briefs passed validation.
- All 15 recommendations followed the
  implemented retention rules.
- All 15 policy sources were correct.
- All nine simulated validation retry tests
  passed.
- The required JSONL output was generated.
- Independent output validation passed.
- Dependency validation passed.

**D5 RETENTION COPILOT IMPLEMENTATION: PASS**


## Limitations and Next Steps

### Limitations

- The project uses synthetic data and fictional
  policies rather than actual Tata Play records.
- Churn prediction is evaluated using a single
  observation and prediction window.
- Random Forest probabilities have not been
  independently calibrated.
- Estimated retention savings are based on the
  specified synthetic business cost function.
- Feature importance and regression coefficients
  do not establish causal relationships.
- K-Means results depend on feature selection,
  scaling and the chosen number of clusters.
- Multicollinearity can make individual regression
  coefficients unstable.
- Spend prediction is trained and evaluated only
  on subscribers who stayed.
- Churn and spend models use separate data splits,
  which may contain overlapping subscribers.
- The retention priority list is a retrospective
  analysis of the Part B test set.
- Revenue at risk is an estimate rather than
  guaranteed recoverable revenue.
- The offline mock LLM is deterministic and
  rule-based, unlike a production language model.
- The RAG rejection threshold has a narrow
  separation margin of approximately 0.030291.
- Retrieval results can vary with embedding
  models, library versions and chunk boundaries.
- Exact-string validation may reject otherwise
  valid responses from a real language model.
- Active offers, coupon usage and previous
  retention offers are not available for complete
  eligibility verification.
- Retention recommendations require human
  approval and do not automatically activate
  offers.

### Next Steps

- Validate churn prediction using multiple
  forward-looking temporal datasets.
- Investigate probability calibration.
- Evaluate retention interventions through
  controlled business experiments.
- Test the support copilot with real language
  models and representative support tickets.
- Expand policy retrieval evaluation using
  additional answerable and unanswerable questions.
- Improve semantic validation of generated
  recommendations.
- Integrate complete retention eligibility checks
  and human approval workflows.
- Monitor model performance, data drift,
  retrieval quality and operational costs.
- Introduce appropriate privacy, security and
  access controls before production deployment.

