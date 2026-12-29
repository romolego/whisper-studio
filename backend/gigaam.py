"""Local GigaAM v4 checkpoints and the subprocess used by the Studio queue."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, get_args

from . import cancellation, runtime


TranscriptionModel = Literal["studio", "large-v3", "gigaam-v4-ctc", "gigaam-v4-rnnt"]
TRANSCRIPTION_MODELS = get_args(TranscriptionModel)
DictationModel = Literal["studio", "gigaam-v4-ctc", "gigaam-v4-rnnt"]
DICTATION_MODELS = get_args(DictationModel)
DEFAULT_MODEL = "gigaam-v4-ctc"
REPO = "ai-sage/GigaAM-v4"
WINDOW_SECONDS = 600.0
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models" / "gigaam-v4"
RUNTIME_DIR = ROOT / "vendor" / "gigaam"
DEPENDENCIES = ("transformers==4.57.6", "omegaconf==2.3.0", "sentencepiece==0.2.1", "soundfile==0.14.0")
PACKAGES = RUNTIME_DIR / "python-v1"
READY_MARKER = ".studio-ready"


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Checkpoint:
    variant: str
    revision: str
    assets: tuple[Asset, ...]


COMMON_ASSETS = (
    Asset("modeling_gigaam.py", 177771, "dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8"),
    Asset("vad_config.json", 767, "a2668614c2e0f8385115b6676c10c4cc02eb105bec4b4982582c56838c4b1141"),
    Asset("vad.safetensors", 5378188, "fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692"),
)

CHECKPOINTS = {
    "gigaam-v4-ctc": Checkpoint("ctc", "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b", (
        Asset("config.json", 5517, "e4fb0cf68ebe043cd456409352c311c8e946d3fc3a8dd3d7239925ba36020588"),
        Asset("model.safetensors", 472290154, "f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed"),
        *COMMON_ASSETS,
    )),
    "gigaam-v4-rnnt": Checkpoint("rnnt", "9fe3ebf50c9e0cce5eed60d546938632238b6a96", (
        Asset("config.json", 2826, "05bc09964ee47e29c1e926ef01d70978e3d686d102f1ca0324067bead88682ca"),
        Asset("model.safetensors", 486276070, "2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a"),
        Asset("e2e_tokenizer.model", 14686, "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39"),
        Asset("raw_tokenizer.model", 15374, "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc"),
        *COMMON_ASSETS,
    )),
}


def model_path(model: str) -> Path:
    return MODELS_DIR / CHECKPOINTS[model].variant


def install_command(model: str) -> str:
    return rf".\.venv\Scripts\python.exe -m scripts.install_gigaam --model {CHECKPOINTS[model].variant}"


def python_runtime(device: str) -> Path | None:
    gpu = ROOT / ".venv_diarization_gpu" / "Scripts" / "python.exe"
    cpu = ROOT / ".venv_diarization_cpu" / "Scripts" / "python.exe"
    candidates = {"cuda": (gpu,), "cpu": (cpu, gpu), "auto": (gpu, cpu)}[device]
    return next((path for path in candidates if path.is_file()), None)


def require_ready(model: str) -> None:
    path = model_path(model)
    command = install_command(model)
    if not (PACKAGES / READY_MARKER).is_file() or python_runtime(runtime.preferred_device()) is None:
        raise RuntimeError(f"Среда GigaAM v4 не установлена. Команда из корня проекта: {command}")
    for asset in CHECKPOINTS[model].assets:
        try:
            if (path / asset.name).stat().st_size == asset.size:
                continue
        except OSError:
            pass
        raise RuntimeError(f"Не установлен файл GigaAM v4 {asset.name}. Команда из корня проекта: {command}")


def worker_env(packages: Path = PACKAGES) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": str(packages),
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
        "HF_HOME": str(RUNTIME_DIR / "hf-cache"),
        "HF_MODULES_CACHE": str(RUNTIME_DIR / "hf-cache" / "modules"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }


def transcribe(
    model: str, source: Path, job_id: str, *, threads: int,
) -> tuple[list[SimpleNamespace], str]:
    require_ready(model)
    device = runtime.preferred_device()
    python = python_runtime(device)
    if python is None:
        raise RuntimeError("Среда PyTorch для выбранного устройства недоступна")
    result = cancellation.run(
        job_id,
        [
            str(python), "-m", "scripts.gigaam_worker", model, str(source),
            "--device", device, "--threads", str(threads),
        ],
        cwd=str(ROOT),
        env=worker_env(),
    )
    if result.returncode:
        last_line = (result.stderr.strip().splitlines() or ["процесс не вернул результат"])[-1]
        raise RuntimeError(f"GigaAM v4: {last_line}")
    try:
        payload = json.loads(result.stdout)
        segments = [
            SimpleNamespace(
                start=segment["start"], end=segment["end"], text=segment["text"],
                words=[SimpleNamespace(
                    start=word["start"], end=word["end"], word=word["text"], probability=None,
                ) for word in segment["words"]],
            )
            for segment in payload["segments"]
        ]
        actual_device = payload["device"]
        if actual_device not in ("cpu", "cuda"):
            raise ValueError("Неизвестное устройство")
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("GigaAM v4 вернула некорректный результат") from exc
    return segments, actual_device
