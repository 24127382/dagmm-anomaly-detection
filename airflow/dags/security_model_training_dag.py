"""Train/evaluate the optional prompt-injection classifier on public data only."""
import os
from datetime import timedelta

from airflow.decorators import dag, task
from airflow.utils.dates import days_ago


@dag(
    dag_id="prompt_injection_security_model_training",
    default_args={"owner": "airflow", "depends_on_past": False, "retries": 1,
                  "retry_delay": timedelta(minutes=5)},
    description="Train DistilBERT on the configured public prompt-injection boundary dataset.",
    schedule_interval=None,
    start_date=days_ago(1),
    catchup=False,
    tags=["security", "distilbert", "prompt-injection"],
)
def security_model_training_pipeline():
    @task(task_id="train_and_evaluate_security_model")
    def train():
        if "/opt/airflow" not in os.sys.path:
            os.sys.path.insert(0, "/opt/airflow")
        from src.security.training import train_security_model

        smoke = os.getenv("SECURITY_SMOKE_TEST", "true").lower() in {"1", "true", "yes", "on"}
        model_id = os.getenv("SECURITY_MODEL_ID", "distilbert-base-uncased")
        output_dir = os.getenv("SECURITY_MODEL_OUTPUT_DIR", "/opt/airflow/artifacts/security-model")
        metrics = train_security_model(
            output_dir=output_dir,
            model_id=model_id,
            split=os.getenv("SECURITY_DATASET_SPLIT", "train"),
            eval_split=os.getenv("SECURITY_EVAL_SPLIT") or None,
            epochs=int(os.getenv("SECURITY_SMOKE_EPOCHS", "1") if smoke else os.getenv("SECURITY_TRAIN_EPOCHS", "3")),
            batch_size=int(os.getenv("SECURITY_BATCH_SIZE", "8" if smoke else "16")),
            learning_rate=float(os.getenv("SECURITY_LEARNING_RATE", "2e-5")),
            max_train_samples=int(os.getenv("SECURITY_SMOKE_MAX_SAMPLES", "128")) if smoke else None,
            max_eval_samples=int(os.getenv("SECURITY_SMOKE_MAX_EVAL_SAMPLES", "64")) if smoke else None,
            cache_dir=os.getenv("HF_CACHE_DIR") or os.getenv("HF_HOME"),
            token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN"),
        )
        print(f"Security model artifacts and metrics saved to {output_dir}: {metrics}")
        return {"output_dir": output_dir, "metrics": metrics}

    train()


security_model_training_dag = security_model_training_pipeline()
