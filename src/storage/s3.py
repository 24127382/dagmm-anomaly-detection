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


def upload_file(local_path: str | Path, bucket: str, key: str, *, client=None) -> str:
    """Upload a file and return its s3:// URI."""
    path = Path(local_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    client = client or create_s3_client()
    client.upload_file(str(path), bucket, key)
    return f"s3://{bucket}/{key}"
