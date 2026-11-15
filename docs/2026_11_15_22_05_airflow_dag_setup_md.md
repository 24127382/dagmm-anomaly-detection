# Project Progress Log: Airflow Training DAG Setup

**Timestamp:** 2026-11-15 22:05 (+07)

**Phase:** 2 - Workflow Orchestration & Local Smoke-Test Preparation

**Status:** DAG Implemented, Ready for Data Download & Local Execution

## 1. Airflow DAG Implementation (`airflow/dags/dagmm_training_dag.py`)

Implemented an Airflow 2.x TaskFlow API pipeline (`dag_id='ecg_dagmm_training_pipeline'`) to orchestrate end-to-end model training and evaluation.

### Pipeline Tasks & Dependencies

1. **`validate_environment_and_data` (`py_task_validate`)**:
   * Checks environment variables `TRAIN_DATA_DIR` (defaults to `./data/nsrdb`) and `SMOKE_TEST` (defaults to `True`).
   * Passes runtime configuration dictionary downstream via XCom.
2. **`train_dagmm_model` (`py_task_train`)**:
   * Initializes `ECGDataset` and `DataLoader` using the validated directory.
   * Dynamically configures `num_epochs = 1` when `SMOKE_TEST=True` (for rapid local verification) or `50` epochs for full baseline training.
   * Trains `DaGMM` model, computes GMM parameters (`phi`, `mu`, `cov`), and exports checkpoint weights to `artifacts/dagmm_ecg_model.pth`.
3. **`evaluate_model_performance` (`py_task_evaluate`)**:
   * Checks for test dataset availability at `TEST_DATA_DIR` (defaults to `./data/mitdb`).
   * Gracefully skips detailed evaluation if test data is absent during local smoke tests, or loads the saved checkpoint and runs `evaluate_ecg_model` (computing ROC-AUC and Average Precision).

**Execution Flow:** `py_task_validate() >> py_task_train() >> py_task_evaluate()`

## 2. Checklist Before Running Tomorrow's Test

1. **Download Datasets Locally**:
   * Place **MIT-BIH Normal Sinus Rhythm Database (NSRDB)** files (`.dat`, `.atr`, `.hea`) into `data/nsrdb/` (or set `TRAIN_DATA_DIR` env var).
   * Place **MIT-BIH Arrhythmia Database (MITDB)** files into `data/mitdb/` (optional for smoke test, required for full evaluation).
   * *Tip for fast local smoke test:* You only need 1–2 patient records (e.g., `16265` in `data/nsrdb/` and `100` in `data/mitdb/`) to verify the entire pipeline in seconds.
2. **Environment & Python Path**:
   * Ensure the repository root is included in `PYTHONPATH` so Airflow workers can import `src.*` modules cleanly (`$env:PYTHONPATH = "$PWD"` in PowerShell).
3. **Start Airflow**:
   * Set `$env:AIRFLOW_HOME = "$PWD/airflow"`, initialize DB (`airflow db init`), create admin user, and run `airflow standalone`.
   * Unpause and trigger `ecg_dagmm_training_pipeline` on `http://localhost:8080`.