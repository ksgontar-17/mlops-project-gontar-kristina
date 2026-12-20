import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price"
NUM_COLS = ["latitude", "longitude", "accommodates", "bathrooms",
            "bedrooms", "beds", "minimum_nights"]
CAT_COLS = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUM_COLS + CAT_COLS


def get_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Не задана переменная окружения {name}")
    return value


def read_data() -> pd.DataFrame:
    s3 = boto3.client(
        "s3",
        endpoint_url=get_env("S3_ENDPOINT_URL"),
        aws_access_key_id=get_env("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=get_env("AWS_SECRET_ACCESS_KEY"),
        region_name=os.environ.get("S3_REGION", "ru-central1"),
    )
    response = s3.get_object(Bucket=get_env("S3_BUCKET"), Key=get_env("S3_KEY"))
    return pd.read_csv(response["Body"])


def prepare_data(df: pd.DataFrame):
    # убираем аномально дорогие объявления (выше 99-го процентиля)
    price_cap = df[TARGET].quantile(0.99)
    df = df[df[TARGET] <= price_cap].copy()

    return train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
    )


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def main() -> None:
    df = read_data()
    print("Данные загружены из S3:", df.shape)

    X_train, X_test, y_train, y_test = prepare_data(df)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
    print(f"R2:   {r2_score(y_test, y_pred):.3f}")

    model_path = Path(os.environ.get("MODEL_PATH", "/artifacts/model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()
