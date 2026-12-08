import os
import requests
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

from src.database import init_db, get_db_session, PipelineRun

DATA_DIR = "/opt/airflow/data"
RAW_PATH = os.path.join(DATA_DIR, "raw_data.csv")
PROCESSED_PATH = os.path.join(DATA_DIR, "dataset.csv")

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "crypto_price_prediction")
MODEL_NAME = os.getenv("MODEL_NAME", "CryptoForecaster")
API_URL = os.getenv(
    "API_URL",
    "https://coingecko.com",
)
MIN_ROWS = int(os.getenv("MIN_ROWS_TO_TRAIN", 100))

mlflow.set_tracking_uri(MLFLOW_URI)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def collect_data():
    # Вершина 1
    os.makedirs(DATA_DIR, exist_ok=True)
    response = requests.get(API_URL, timeout=15)
    response.raise_for_status()
    data = response.json()

    records = []
    for item in data:
        records.append({
            "timestamp": pd.Timestamp.utcnow().isoformat(),
            "symbol": item.get("symbol"),
            "current_price": item.get("current_price"),
            "market_cap": item.get("market_cap"),
            "total_volume": item.get("total_volume"),
            "high_24h": item.get("high_24h"),
            "low_24h": item.get("low_24h"),
            "price_change_pct_24h": item.get("price_change_percentage_24h"),
        })

    df_new = pd.DataFrame(records)
    if os.path.exists(RAW_PATH):
        df_new.to_csv(RAW_PATH, mode="a", header=False, index=False)
    else:
        df_new.to_csv(RAW_PATH, index=False)


def preprocess_data():
    # Вершина 2
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError("Сырые данные не найдены.")

    df = pd.read_csv(RAW_PATH)
    df = df.dropna(subset=["current_price", "total_volume", "high_24h", "low_24h"])
    df = df.drop_duplicates(subset=["timestamp", "symbol"])

    df["spread_24h"] = df["high_24h"] - df["low_24h"]
    df["volume_to_cap"] = df["total_volume"] / (df["market_cap"] + 1e-6)
    df["price_change_pct_24h"] = df["price_change_pct_24h"].fillna(0.0)

    df = df.sort_values(["symbol", "timestamp"])
    df["target_price"] = df.groupby("symbol")["current_price"].shift(-1)
    df_clean = df.dropna(subset=["target_price"])

    df_clean.to_csv(PROCESSED_PATH, index=False)


def train_and_evaluate():
    # Вершины 3 и 4
    init_db()
    df = pd.read_csv(PROCESSED_PATH)
    num_rows = len(df)

    if num_rows < MIN_ROWS:
        with get_db_session() as session:
            stat = PipelineRun(
                dataset_rows=num_rows,
                status=f"SKIPPED_NOT_ENOUGH_DATA ({num_rows}/{MIN_ROWS})"
            )
            session.add(stat)
        return

    features = [
        "current_price",
        "total_volume",
        "high_24h",
        "low_24h",
        "spread_24h",
        "volume_to_cap",
        "price_change_pct_24h",
    ]
    X = df[features]
    y = df["target_price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", 20, 100)
        max_depth = trial.suggest_int("max_depth", 3, 15)
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        return root_mean_squared_error(y_test, preds)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=10)
    best_params = study.best_params

    with mlflow.start_run() as run:
        model = RandomForestRegressor(**best_params, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        cand_rmse = float(root_mean_squared_error(y_test, preds))
        cand_mae = float(mean_absolute_error(y_test, preds))

        mlflow.log_params(best_params)
        mlflow.log_metric("candidate_rmse", cand_rmse)
        mlflow.log_metric("candidate_mae", cand_mae)
        mlflow.log_metric("dataset_rows", num_rows)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME
        )
        cand_version = model_info.registered_model_version

        prod_versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        prod_rmse = None
        prod_version_num = None
        is_promoted = False

        if not prod_versions:
            client.transition_model_version_stage(
                name=MODEL_NAME, version=cand_version, stage="Production"
            )
            is_promoted = True
            prod_version_num = cand_version
            prod_rmse = cand_rmse
        else:
            prod_v = prod_versions[0]
            prod_version_num = prod_v.version
            prod_model_uri = f"models:/{MODEL_NAME}/Production"
            prod_model = mlflow.sklearn.load_model(prod_model_uri)
            prod_preds = prod_model.predict(X_test)
            prod_rmse = float(root_mean_squared_error(y_test, prod_preds))

            mlflow.log_metric("prod_rmse", prod_rmse)
            mlflow.log_metric("rmse_diff", prod_rmse - cand_rmse)

            if cand_rmse < prod_rmse:
                client.transition_model_version_stage(
                    name=MODEL_NAME,
                    version=cand_version,
                    stage="Production",
                    archive_existing_versions=True
                )
                is_promoted = True
                prod_version_num = cand_version

        mlflow.log_metric("is_promoted", int(is_promoted))

        with get_db_session() as session:
            stat = PipelineRun(
                dataset_rows=num_rows,
                candidate_version=str(cand_version),
                prod_version=str(prod_version_num),
                candidate_rmse=cand_rmse,
                prod_rmse=prod_rmse,
                is_promoted=is_promoted,
                status="SUCCESS"
            )
            session.add(stat)
