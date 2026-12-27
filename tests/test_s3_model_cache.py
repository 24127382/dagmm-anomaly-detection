import hashlib

import pytest

from src.storage.s3 import cached_s3_file, cached_s3_prefix


class FakeS3:
    def __init__(self, objects):
        self.objects = objects
        self.downloads = []

    def head_object(self, *, Bucket, Key):
        data = self.objects[(Bucket, Key)]
        return {"ContentLength": len(data), "ETag": f'"{hashlib.md5(data).hexdigest()}"'}

    def download_file(self, bucket, key, destination):
        self.downloads.append((bucket, key))
        with open(destination, "wb") as stream:
            stream.write(self.objects[(bucket, key)])


def test_cached_s3_file_is_verified_and_reused(tmp_path):
    client = FakeS3({("model-bucket", "checkpoints/dagmm.pth"): b"checkpoint"})
    uri = "s3://model-bucket/checkpoints/dagmm.pth"

    with cached_s3_file(uri, cache_dir=tmp_path, client=client) as path:
        assert path.read_bytes() == b"checkpoint"
    with cached_s3_file(uri, cache_dir=tmp_path, client=client) as path:
        assert path.stat().st_size > 0

    assert client.downloads == [("model-bucket", "checkpoints/dagmm.pth")]


def test_cached_s3_file_rejects_empty_remote_object(tmp_path):
    client = FakeS3({("model-bucket", "empty.pth"): b""})
    with pytest.raises(ValueError, match="empty"):
        with cached_s3_file("s3://model-bucket/empty.pth", cache_dir=tmp_path, client=client):
            pass


def test_cached_s3_prefix_syncs_required_files_and_holds_cache_directory(tmp_path):
    names = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    prefix = "checkpoints/security-distilbert/"
    objects = {("model-bucket", prefix + name): name.encode() for name in names}
    client = FakeS3(objects)

    with cached_s3_prefix("s3://model-bucket/" + prefix, names, cache_dir=tmp_path, client=client) as directory:
        assert {path.name for path in directory.iterdir() if path.is_file() and path.name in names} == set(names)
        assert all((directory / name).stat().st_size > 0 for name in names)

    assert len(client.downloads) == len(names)
