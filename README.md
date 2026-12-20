# Итоговый проект по ML/DL Ops
## Автор проекта
Гонтарь Кристина Сергеевна, студентка 2 курса программы "Аналитика больших данных"

## Задача
Цель проекта — построить воспроизводимый процесс машинного обучения, охватывающий сбор и предварительную обработку данных, обучение моделей, отслеживание экспериментов, развертывание в контейнерах, автоматизированное тестирование и анализ прогнозов.

В качестве прикладной задачи выбрана регрессия: предсказание цены за ночь объявления о краткосрочной аренде жилья по его характеристикам (количество гостей, спален, ванных, район, тип жилья и т.д.). Целевая переменная — `price`. Метрики на тестовой выборке: MAE, RMSE, R².

## Данные
В проекте используются общедоступные данные о предложениях жилья на Airbnb. Таблица состоит из 5724 объявлений, 13 столбцов, данные читаются напрямую из S3-совместимого хранилища через boto3. Для доступа нужны ключи, которые передаются через переменные окружения

## Структура проекта
```
mlops-project-gontar-kristina/
├── .github/
│   └── workflows/
│       └── tests.yml          # CI, запуск pytest в GitHub Actions
├── notebooks/
│   ├── 01_training.ipynb      # обучение модели
│   └── 02_pipeline.ipynb      # sklearn Pipeline, сохранение model.pkl
│   └── 03_mlflow.ipynb        # эксперименты MLflow
├── src/
│   ├── train.py               # скрипт обучения
│   └── api.py                 # FastAPI-приложение
├── artifacts/
│   └── .gitkeep               # папка для локального model.pkl (в Git не хранится)
├── tests/
│   ├── conftest.py            # общие заготовки для тестов
│   ├── test_data.py           # чтение и подготовка данных
│   ├── test_pipeline.py       # преобразования, предсказания, сохранение Pipeline
│   └── test_api.py            # запрос POST /predict
├── sample_data/
│   ├── predictions_base.csv   # базовая выборка с предсказаниями
│   └── predictions_new.csv    # новая выборка с предсказаниями
├── app.py                     # Streamlit-приложение для анализа предсказаний
├── pytest.ini                 # настройки pytest
├── Dockerfile.train           # образ для обучения
├── Dockerfile.api             # образ для API
├── requirements-train.txt     # зависимости контейнера обучения
├── requirements-api.txt       # зависимости контейнера API
├── requirements-test.txt      # зависимости для запуска тестов
├── requirements-streamlit.txt # зависимости для запуска Streamlit-приложения
├── compose.yaml               # запуск сервисов train и api
├── .env.example               # шаблон переменных окружения (параметры и ключи S3)
├── .dockerignore              # что не попадает в Docker-образ
├── .gitignore                 # что не попадает в Git
└── README.md
```

## Настройка S3
Ключи не хранятся в Git. Нужно задать переменные окружения (как в шаблоне `.env.example`):
- `S3_ENDPOINT_URL`
- `S3_BUCKET`
- `S3_KEY`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`

## Модель
Единый sklearn Pipeline: ColumnTransformer (числовые признаки: заполнение пропусков медианой, категориальные: one-hot кодирование) и RandomForestRegressor, обучаемый на логарифме цены, поэтому Pipeline возвращает цену в обычных единицах. Объявления дороже 99-го перцентиля цены исключаются как выбросы до разбиения на train/test. Обученный Pipeline сохраняется в `artifacts/model.pkl`.

## Запуск (Docker Compose)
1. Создайте файл `.env` из шаблона и впишите свои значения:
   ```bash
   cp .env.example .env
   ```
2. Запустите обучение и API одной командой:
   ```bash
   docker compose up --build
   ```
   Сначала сервис `train` читает данные из S3, обучает модель, выводит метрики, сохраняет `model.pkl` в Docker volume `model_data` и завершается с кодом 0. После этого стартует сервис `api`, который загружает модель из того же volume.
3. API доступен на `http://localhost:8000`.
4. Проверить, что модель появилась в volume:
   ```bash
   docker run --rm -v mlops-hw1_model_data:/artifacts alpine ls -lh /artifacts
   ```
5. Пример запроса:
   ```bash
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"latitude": 51.51, "longitude": -0.12, "accommodates": 2, "bathrooms": 1.0, "bedrooms": 1.0, "beds": 1.0, "minimum_nights": 2, "neighbourhood_cleansed": "Westminster", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
   ```
6. Остановить: `docker compose down`

## Эксперименты (MLflow)
В ноутбуке `notebooks/03_mlflow.ipynb` я подключила MLflow к обучению модели из `src/train.py`. Для каждого запуска MLflow записывает настройки модели (`n_estimators` и `max_depth`), результаты на тестовой выборке (MAE, RMSE, R^2) и сохраняет обученный Pipeline. Всего было сделано три запуска с разными параметрами, сравнение выведено в ноутбуке через mlflow.search_runs().

## Тесты
Тесты лежат в папке `tests/` и запускаются командой `pytest`. Они не требуют S3, Docker и полного обучения, так как чтение из S3 заменено искусственным клиентом, а модель обучается на маленьком наборе данных. Проверяется чтение и подготовка данных, преобразования и количество предсказаний Pipeline, сохранение и загрузка Pipeline, а также запрос `POST /predict` через FastAPI TestClient.

## CI
Workflow `.github/workflows/tests.yml` запускается при каждом `push` и `pull_request`. Результаты запусков видны на вкладке **Actions** репозитория.

## Streamlit
`app.py` локальное приложение для анализа результатов инференса. Оно принимает CSV с предсказаниями и показывает число объектов,
статистики и распределение предсказаний, а также сравнивает базовую и новую выборки.

Запуск:
```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```
Готовые CSV для примера лежат в `sample_data/`. Это предсказания модели на объявлениях из тестовой выборки: `predictions_base.csv` - это случайная половина, `predictions_new.csv` - это оставшиеся объявления на 4 и более гостей.
