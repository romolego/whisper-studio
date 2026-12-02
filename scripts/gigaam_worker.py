"""Recognize one local audio file in the pinned GigaAM PyTorch environment."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from backend import gigaam


def recognize(model_key: str, source: str, requested_device: str, threads: int) -> dict:
    import torch
    from transformers import AutoModel
    from transformers.utils import logging

    torch.set_num_threads(threads)
    logging.disable_progress_bar()
    device = "cpu"
    if requested_device != "cpu":
        if torch.cuda.is_available():
            try:
                torch.ones(1, device="cuda").sum().item()
                device = "cuda"
            except RuntimeError:
                if requested_device == "cuda":
                    raise
        if requested_device == "cuda" and device != "cuda":
            raise RuntimeError("выбрана NVIDIA CUDA, но PyTorch не смог запустить вычисления на видеокарте")

    path = gigaam.model_path(model_key)
    for asset in gigaam.CHECKPOINTS[model_key].assets:
        # Transformers исполняет Python из каталога модели. Загружаем только
        # проверенный код и конфигурацию из закреплённой ревизии.
        if asset.name.endswith((".py", ".json")):
            actual = hashlib.sha256((path / asset.name).read_bytes()).hexdigest()
            if actual != asset.sha256:
                raise RuntimeError(f"файл {asset.name} изменён. {gigaam.install_command(model_key)}")
    model = AutoModel.from_pretrained(
        str(path), trust_remote_code=True, local_files_only=True,
        device=device, fp16_encoder=device == "cuda",
    ).eval()
    result = model.transcribe_longform(
        source, word_timestamps=True,
        fr_batch_size=16 if device == "cuda" else 4,
    )["e2e"]
    return {
        "device": device,
        "segments": [
            {
                "start": segment.start, "end": segment.end, "text": segment.text,
                "words": [asdict(word) for word in segment.words or ()],
            }
            for segment in result.segments
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=gigaam.CHECKPOINTS)
    parser.add_argument("source", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    try:
        result = recognize(args.model, str(args.source), args.device, args.threads)
    except Exception as exc:
        print(str(exc).strip() or type(exc).__name__, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
