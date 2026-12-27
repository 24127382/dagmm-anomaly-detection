"""S3 helpers for private ECG signal objects."""
from __future__ import annotations

import os
import json
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def create_s3_client():
    """Create an S3 client using environment credentials or the AWS credential chain."""
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover - depends on deployment extras
        raise RuntimeError("Install boto3 to use S3 storage (pip install boto3).") from exc

    kwargs: dict[str, Any] = {
        "region_name": os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION", "ap-southeast-2")
    }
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


def _model_cache_root(cache_dir: str | Path | None = None) -> Path:
    configured = cache_dir or os.getenv("MODEL_CACHE_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "ecg-models"


@contextmanager
def _file_lock(path: Path):
    """Cross-process lock shared by the Linux services and local Windows runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            if lock_file.read(1) == b"":
                lock_file.write(b"0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _sync_object(bucket: str, key: str, target: Path, client) -> Path:
    """Update one cache object atomically. Caller must hold the related lock."""
    try:
        metadata = client.head_object(Bucket=bucket, Key=key)
    except Exception as exc:
        raise RuntimeError(f"Cannot inspect S3 checkpoint s3://{bucket}/{key}: {exc}") from exc
    expected_size = int(metadata.get("ContentLength", 0))
    if expected_size <= 0:
        raise ValueError(f"S3 checkpoint s3://{bucket}/{key} is empty (size={expected_size}).")
    signature = json.dumps({
        "etag": str(metadata.get("ETag", "")).strip('"'),
        "last_modified": str(metadata.get("LastModified", "")),
        "size": expected_size,
    }, sort_keys=True)
    marker = target.with_name("." + target.name + ".s3meta")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        cached_signature = marker.read_text(encoding="utf-8")
    except OSError:
        cached_signature = ""
    if target.is_file() and target.stat().st_size == expected_size and cached_signature == signature:
        return target

    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    marker_tmp = marker.with_name(f".{marker.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        try:
            client.download_file(bucket, key, str(temporary))
        except Exception as exc:
            raise RuntimeError(f"Cannot download S3 checkpoint s3://{bucket}/{key}: {exc}") from exc
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise ValueError(f"Downloaded S3 checkpoint s3://{bucket}/{key} is missing or empty.")
        if temporary.stat().st_size != expected_size:
            raise ValueError(
                f"Downloaded S3 checkpoint s3://{bucket}/{key} has {temporary.stat().st_size} bytes; "
                f"expected {expected_size}."
            )
        os.replace(temporary, target)
        marker_tmp.write_text(signature, encoding="utf-8")
        os.replace(marker_tmp, marker)
    finally:
        temporary.unlink(missing_ok=True)
        marker_tmp.unlink(missing_ok=True)
    return target


@contextmanager
def cached_s3_file(uri: str, *, cache_dir: str | Path | None = None, client=None):
    """Yield a verified local S3 object while holding its inter-process cache lock."""
    bucket, key = parse_s3_uri(uri)
    if ".." in Path(key).parts:
        raise ValueError(f"Unsafe S3 cache key: {key!r}")
    target = _model_cache_root(cache_dir) / bucket / Path(*key.split("/"))
    with _file_lock(target.with_name(target.name + ".lock")):
        local = _sync_object(bucket, key, target, client or create_s3_client())
        yield local


@contextmanager
def cached_s3_prefix(prefix_uri: str, filenames: list[str], *, cache_dir: str | Path | None = None, client=None):
    """Sync and lock a fixed set of S3 prefix files for the complete model load."""
    bucket, prefix = parse_s3_uri(prefix_uri.rstrip("/"))
    if not prefix.endswith("/"):
        prefix += "/"
    names = [str(name) for name in filenames]
    if not names or any(Path(name).name != name or name in {"", ".", ".."} for name in names):
        raise ValueError("S3 prefix filenames must be non-empty plain filenames.")
    directory = _model_cache_root(cache_dir) / bucket / Path(*prefix.rstrip("/").split("/"))
    s3 = client or create_s3_client()
    with _file_lock(directory.with_name(directory.name + ".lock")):
        local_files = [_sync_object(bucket, prefix + name, directory / name, s3) for name in names]
        if any(not path.is_file() or path.stat().st_size <= 0 for path in local_files):
            raise ValueError(f"S3 model prefix {prefix_uri!r} contains a missing or empty model file.")
        yield directory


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
