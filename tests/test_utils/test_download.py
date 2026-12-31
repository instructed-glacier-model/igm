import subprocess
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from igm.common.utilities.misc import download_unzip_and_store

URL = "https://example.invalid/data.zip"


@pytest.fixture
def wget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def download(args, **kwargs):
        with zipfile.ZipFile(args[2], "w") as archive:
            archive.writestr("first.nc", b"replacement")
            archive.writestr("nested/second.nc", b"new")

    with patch("subprocess.run", side_effect=download) as mock:
        yield mock


@pytest.mark.parametrize(
    "files", [["nested/second.nc"], ["first.nc", "nested/second.nc"]]
)
def test_shared_cache(tmp_path, wget, files):
    folder = tmp_path / "data"
    folder.mkdir()
    first = folder / "first.nc"
    first.write_bytes(b"cached")

    download_unzip_and_store(URL, folder, files)
    assert first.read_bytes() == b"cached"
    assert (folder / "nested/second.nc").read_bytes() == b"new"
    download_unzip_and_store(URL, folder, files)
    wget.assert_called_once()


@pytest.mark.parametrize("files", [(), ("first.nc",)])
def test_cold_cache_and_repeat(tmp_path, wget, files):
    folder = tmp_path / "data"
    download_unzip_and_store(URL, folder, files)
    assert (folder / "first.nc").read_bytes() == b"replacement"
    download_unzip_and_store(URL, folder, files)
    wget.assert_called_once()


def test_missing_archive_member(tmp_path, wget):
    folder = tmp_path / "data"
    folder.mkdir()
    with pytest.raises(FileNotFoundError, match="absent.nc"):
        download_unzip_and_store(URL, folder, ["absent.nc"])
    assert not list(folder.iterdir())


def test_failed_download(tmp_path, wget):
    wget.side_effect = subprocess.CalledProcessError(1, "wget")
    folder = tmp_path / "data"
    with pytest.raises(subprocess.CalledProcessError):
        download_unzip_and_store(URL, folder, ["first.nc"])
    assert wget.call_args.kwargs["check"]
    assert not folder.exists()


def test_directory_is_not_a_file(tmp_path, wget):
    (tmp_path / "first.nc").mkdir()
    with pytest.raises(IsADirectoryError):
        download_unzip_and_store(URL, tmp_path, ["first.nc"])
    wget.assert_not_called()


@pytest.mark.parametrize("directory", [True, False])
def test_reject_indirect_cache_paths(tmp_path, wget, directory):
    folder = tmp_path / "data"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    nested = folder / "nested"
    try:
        if directory:
            nested.symlink_to(outside, target_is_directory=True)
        else:
            nested.mkdir()
            (nested / "second.nc").symlink_to(outside / "second.nc")
    except OSError as exc:
        pytest.skip(f"Cannot create test symlink: {exc}")

    with pytest.raises(ValueError, match="Indirect cache path"):
        download_unzip_and_store(URL, folder, ["nested/second.nc"])
    assert not list(outside.iterdir())
    assert not (folder / "first.nc").exists()


def test_concurrent_cache_fill(tmp_path, wget, monkeypatch):
    target = tmp_path / "first.nc"
    original_open = Path.open

    def open_after_fill(path, mode="r", *args, **kwargs):
        if path == target and "b" in mode and "r" not in mode:
            with original_open(path, "xb") as other:
                other.write(b"other writer")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_after_fill)
    download_unzip_and_store(URL, tmp_path, ["first.nc"])
    assert target.read_bytes() == b"other writer"
