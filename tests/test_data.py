import io
import pytest
import train


class FakeS3Client:

    def __init__(self, csv_bytes):
        self.csv_bytes = csv_bytes

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.csv_bytes)}


def set_s3_env(monkeypatch):
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test/train.csv")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")


def test_read_data_from_mocked_s3(monkeypatch, small_df):
    set_s3_env(monkeypatch)
    csv_bytes = small_df.to_csv(index=False).encode("utf-8")
    monkeypatch.setattr(
        train.boto3, "client", lambda *args, **kwargs: FakeS3Client(csv_bytes)
    )

    df = train.read_data()

    assert df.shape == small_df.shape
    assert set(train.FEATURES + [train.TARGET]).issubset(df.columns)


def test_read_data_requires_env_variables(monkeypatch):
    monkeypatch.delenv("S3_ENDPOINT_URL", raising=False)
    with pytest.raises(RuntimeError):
        train.read_data()


def test_prepare_data_removes_price_outlier(split, small_df):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) + len(X_test) == len(small_df) - 1
    assert max(y_train.max(), y_test.max()) < 100000


def test_prepare_data_keeps_only_feature_columns(split):
    X_train, X_test, _, _ = split
    assert list(X_train.columns) == train.FEATURES
    assert list(X_test.columns) == train.FEATURES
