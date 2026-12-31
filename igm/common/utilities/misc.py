import logging
import importlib.metadata
import importlib.util
import subprocess
from pathlib import Path
import sys
from typing import Tuple


def download_unzip_and_store(url, folder_path, expected_files=()) -> None:
    """Fetch missing inputs, keeping the directory check for folder-based inputs."""
    import os
    import shutil
    import tempfile
    import zipfile

    folder = Path(os.path.abspath(folder_path))
    folder = folder.parent.resolve() / folder.name
    missing = [name for name in expected_files if not (folder / name).is_file()]
    if not missing and folder.is_dir():
        logging.info(f"The data already exists at '{folder}'")
        return

    for name in missing:
        if (folder / name).is_dir():
            raise IsADirectoryError(folder / name)

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "download.zip"
        extracted = Path(tmp) / "data"
        subprocess.run(["wget", "-O", str(archive), url], check=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extracted)

        # Validate the archive before adding anything to a shared cache.
        for name in missing:
            if not (extracted / name).is_file():
                raise FileNotFoundError(f"Downloaded archive is missing {name}")

        # Check every destination before writing, including dangling links and
        # directory junctions in an existing cache.
        for source in extracted.rglob("*"):
            target = folder / source.relative_to(extracted)
            if target.resolve() != target:
                raise ValueError(f"Indirect cache path: {target}")

        folder.mkdir(parents=True, exist_ok=True)
        for source in extracted.rglob("*"):
            target = folder / source.relative_to(extracted)
            if source.is_dir():
                target.mkdir(exist_ok=True)
            else:
                try:
                    output = target.open("xb")
                except FileExistsError:
                    if target.is_file():
                        continue
                    raise
                with output, source.open("rb") as data:
                    shutil.copyfileobj(data, output)


class TeeStream:
    """Tees a stream to both terminal and a file, with no formatting overhead."""

    def __init__(self, original_stream, file_path, mode="w"):
        self.original_stream = original_stream
        self.file = open(
            file_path, mode, encoding="utf-8", buffering=1
        )  # line-buffered

    def write(self, message):
        self.original_stream.write(message)
        self.file.write(message)

    def flush(self):
        self.original_stream.flush()
        self.file.flush()

    def isatty(self):
        return False

    def close(self):
        self.file.close()


def add_logger(cfg, state) -> None:

    logger = logging.getLogger("igm")
    logger.setLevel(cfg.core.igm_logging_level)

    # Prevent messages from propagating to Hydra's root logger (avoids duplicates)
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(cfg.core.igm_logging_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler — Hydra already set cwd to the output dir, so this lands there
    file_handler = logging.FileHandler("igm.log", mode="w", encoding="utf-8")
    file_handler.setLevel(cfg.core.igm_logging_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    state.logger = logger

    # Tee stdout/stderr directly to file - no logger overhead
    sys.stdout = TeeStream(sys.__stdout__, "terminal.log")
    sys.stderr = TeeStream(
        sys.__stderr__, "terminal.log", mode="a"
    )  # append so both go to same file


def get_igm_version() -> Tuple[str, str]:
    """Return (source, version) identifying the running IGM code.

    A git checkout (``pip install -e .`` from a clone) is reported as
    ``("git", <short hash>)``; a regular install of the ``igm-model``
    distribution (PyPI) as ``("pypi", <version>)``. The git check comes first
    because an editable install also registers the distribution metadata, and
    the commit hash is the more precise identifier in that case.
    """
    # This file lives at <repo>/igm/common/utilities/misc.py.
    igm_root = Path(__file__).resolve().parents[3]
    if (igm_root / ".git").exists():
        try:
            hash = (
                subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],
                    cwd=igm_root,
                    stderr=subprocess.DEVNULL,
                )
                .decode()
                .strip()
            )
            return ("git", hash)
        except Exception:
            pass

    try:
        # "igm-model" is the PyPI distribution name (setup.py), not "igm".
        version = importlib.metadata.version("igm-model")
        return ("pypi", version)
    except importlib.metadata.PackageNotFoundError:
        pass

    return ("unknown", "unknown")


def write_igm_version(output_dir: Path) -> None:
    source, version = get_igm_version()
    with open(output_dir / "version.txt", "w", encoding="utf-8") as f:
        f.write(f"source: {source}\n")
        f.write(f"version: {version}\n")
