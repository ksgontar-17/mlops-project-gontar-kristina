import pickle
import numpy as np
import train


def test_preprocess_output_has_no_missing_values(fitted_pipeline, split):
    _, X_test, _, _ = split
    transformed = fitted_pipeline.named_steps["preprocess"].transform(X_test)

    assert transformed.shape[0] == len(X_test)
    assert transformed.shape[1] > len(train.NUM_COLS)
    assert not np.isnan(transformed).any()


def test_pipeline_returns_one_prediction_per_row(fitted_pipeline, split):
    _, X_test, _, _ = split
    predictions = fitted_pipeline.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_pipeline_handles_unseen_category(fitted_pipeline, split):
    _, X_test, _, _ = split
    X_new = X_test.head(3).copy()
    X_new["neighbourhood_cleansed"] = "Some New District"

    assert len(fitted_pipeline.predict(X_new)) == 3


def test_saved_pipeline_gives_same_predictions(fitted_pipeline, split, tmp_path):
    _, X_test, _, _ = split
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    with open(model_path, "rb") as f:
        loaded_pipeline = pickle.load(f)

    assert np.allclose(
        loaded_pipeline.predict(X_test), fitted_pipeline.predict(X_test)
    )
