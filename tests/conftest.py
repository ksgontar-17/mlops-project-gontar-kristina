import numpy as np
import pandas as pd
import pytest

import train


@pytest.fixture(scope="session")
def small_df():
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame({
        "listing_id": np.arange(n),
        "snapshot_date": "2026-03-21",
        "latitude": rng.uniform(51.3, 51.7, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": rng.integers(1, 7, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0], n),
        "bedrooms": rng.choice([1.0, 2.0, 3.0], n),
        "beds": rng.choice([1.0, 2.0, 3.0], n),
        "minimum_nights": rng.choice([1.0, 2.0, 3.0], n),
        "neighbourhood_cleansed": rng.choice(["Westminster", "Camden", "Hackney"], n),
        "property_type": rng.choice(["Entire rental unit", "Private room in home"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(50, 300, n).round(2),
    })
    df.loc[0, "bathrooms"] = np.nan
    df.loc[n - 1, "price"] = 100000.0
    return df


@pytest.fixture(scope="session")
def split(small_df):
    return train.prepare_data(small_df)


@pytest.fixture(scope="session")
def fitted_pipeline(split):
    X_train, X_test, y_train, y_test = split
    pipeline = train.build_pipeline()
    pipeline.set_params(model__regressor__n_estimators=5)
    pipeline.fit(X_train, y_train)
    return pipeline
