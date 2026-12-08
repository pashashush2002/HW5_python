# Задание 5 для курса Python

Мной были выбраны котировки криптовалют для пайплайна в Графане.

## Структура репозитория
В директории /src БД и пайплайны airflow. В /api для Grafana. Есть еще cron-настройка в airflow/dag

## Запуск системы
   ```bash
   docker-compose up -d --build
   ```

## Доступ к интерфейсам
* **Airflow UI:** `http://localhost:8080` (логин/пароль: `admin` / `admin`). Активируйте DAG `crypto_mlops_pipeline`.
* **MLflow UI:** `http://localhost:5000` (эксперименты и реестр моделей `CryptoForecaster`).
* **FastAPI Swagger:** `http://localhost:8000/docs` (тестирование эндпоинта `/predict`).
* **Grafana:** `http://localhost:3000` (логин/пароль: `admin` / `admin`).

## Настройка дашборда в Grafana
1. Перейдите в **Connections -> Data Sources -> Add data source -> PostgreSQL**.
2. Укажите параметры из `.env`.
3. Создайте дашборд с SQL-запросами к таблице `pipeline_run_stats`:
   * **График RMSE:**
     ```sql
     SELECT run_timestamp AS time, candidate_rmse, prod_rmse
     FROM pipeline_run_stats
     WHERE status = 'SUCCESS'
     ORDER BY run_timestamp;
     ```
   * **Текущая версия Prod-модели и объем датасета:**
     ```sql
     SELECT run_timestamp, prod_version, dataset_rows, is_promoted
     FROM pipeline_run_stats
     ORDER BY run_timestamp DESC LIMIT 10;
     ```
