"""S3 helpers for private ECG signal objects."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def create_s3_client():
    """Create an S3 client using environment credentials or the AWS credential chain."""
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover - depends on deployment extras
        raise RuntimeError("Install boto3 to use S3 storage (pip install boto3).") from exc

    kwargs: dict[str, Any] = {"region_name": os.getenv("AWS_DEFAULT_REGION", "ap-southeast-2")}
    endpoint = os.getenv("S3_ENDPOINT_URL")
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    session_token = os.getenv("AWS_SESSION_TOKEN")
    if access_key and secret_key:
        kwargs.update(aws_access_key_id=access_key, aws_secret_access_key=secret_key)
        if session_token:
            kwargs["aws_session_token"] = session_token
    return boto3.client("s3", **kwargs)


def upload_file(local_path: str | Path, bucket: str, key: str, *, client=None, content_type: str | None = None) -> str:
    """Upload a file and return its s3:// URI."""
    path = Path(local_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    client = client or create_s3_client()
    if content_type:
        client.upload_file(str(path), bucket, key, ExtraArgs={"ContentType": content_type})
    else:
        client.upload_file(str(path), bucket, key)
    return f"s3://{bucket}/{key}"


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split a private s3://bucket/key URI."""
    from urllib.parse import urlparse

    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"Invalid S3 URI: {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def download_file(uri: str, local_path: str | Path, *, client=None) -> Path:
    """Download an S3 object to a caller-managed temporary/local path."""
    bucket, key = parse_s3_uri(uri)
    path = Path(local_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    (client or create_s3_client()).download_file(bucket, key, str(path))
    return path


def load_npz(uri: str, *, client=None, signal_key: str = "signal"):
    """Load signal and optional metadata from a compressed NPZ, then remove temp file."""
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="ecg-s3-") as temp_dir:
        path = download_file(uri, Path(temp_dir) / "signal.npz", client=client)
        with np.load(path, allow_pickle=False) as archive:
            if signal_key not in archive:
                raise ValueError(f"NPZ object {uri!r} has no {signal_key!r} array")
            signal = np.asarray(archive[signal_key], dtype=np.float32).copy()
            metadata = {key: np.asarray(archive[key]).copy() for key in archive.files if key != signal_key}
    return signal, metadata
