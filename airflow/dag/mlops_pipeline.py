import sys
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.append("/opt/airflow")
from src.tasks import collect_data, preprocess_data, train_and_evaluate

default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    dag_id="crypto_mlops_pipeline",
    default_args=default_args,
    description="molps",
    schedule_interval="*/5 * * * *",  # Запуск каждые 5 минут cron
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
) as dag:

    task_collect = PythonOperator(
        task_id="collect_data",
        python_callable=collect_data,
    )

    task_preprocess = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )

    task_train_eval = PythonOperator(
        task_id="train_and_evaluate",
        python_callable=train_and_evaluate,
    )

    task_collect >> task_preprocess >> task_train_eval
