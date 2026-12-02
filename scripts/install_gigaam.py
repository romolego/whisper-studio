"""Install the optional GigaAM v4 models beside the existing Studio runtime."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from filelock import FileLock
from huggingface_hub import hf_hub_download

from backend import gigaam, runtime


def install_packages(python: Path) -> None:
    if (gigaam.PACKAGES / gigaam.READY_MARKER).is_file():
        return
    gigaam.RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="setup-", dir=gigaam.RUNTIME_DIR) as temporary:
        target = Path(temporary) / "packages"
        subprocess.run(
            [
                str(python), "-m", "pip", "--disable-pip-version-check", "--cache-dir",
                str(gigaam.RUNTIME_DIR / "pip-cache"), "install", "--target", str(target),
                *gigaam.DEPENDENCIES,
            ],
            check=True,
        )
        subprocess.run(
            [
                str(python), "-c",
                "import torch, torchaudio, soundfile, omegaconf, sentencepiece; "
                "from transformers import AutoModel; print('PyTorch', torch.__version__)",
            ],
            cwd=gigaam.ROOT,
            env=gigaam.worker_env(target),
            check=True,
        )
        (target / gigaam.READY_MARKER).touch()
        try:
            target.rename(gigaam.PACKAGES)
        except OSError:
            # Второй запуск установщика мог закончить первым.
            if not (gigaam.PACKAGES / gigaam.READY_MARKER).is_file():
                raise


def matches(path: Path, asset: gigaam.Asset) -> bool:
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == asset.sha256


def install_model(model: str) -> None:
    checkpoint = gigaam.CHECKPOINTS[model]
    destination = gigaam.model_path(model)
    download_dir = gigaam.MODELS_DIR / f".{checkpoint.variant}-download"
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(str(download_dir.with_suffix(".lock"))):
        for asset in checkpoint.assets:
            path = destination / asset.name
            if matches(path, asset):
                continue
            downloaded = Path(hf_hub_download(
                gigaam.REPO, filename=asset.name, revision=checkpoint.revision,
                local_dir=download_dir, token=False,
            ))
            if not matches(downloaded, asset):
                downloaded.unlink(missing_ok=True)
                raise RuntimeError(f"Файл {asset.name} не прошёл проверку SHA-256")
            downloaded.replace(path)
    gigaam.require_ready(model)
    print(f"GigaAM v4 {checkpoint.variant.upper()} · готова · {destination}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ctc", "rnnt", "both"), default="both")
    args = parser.parse_args()
    python = gigaam.python_runtime(runtime.preferred_device())
    if python is None:
        print("Сначала установите Studio со средой PyTorch по инструкции INSTALL.md.", file=sys.stderr)
        return 1
    try:
        install_packages(python)
        for key, checkpoint in gigaam.CHECKPOINTS.items():
            if args.model in ("both", checkpoint.variant):
                install_model(key)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Установка GigaAM v4 прервана: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
