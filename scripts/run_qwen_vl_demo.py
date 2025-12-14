"""Demo script that runs the real Qwen2.5-VL 3B model on a local image."""
from __future__ import annotations

import argparse
from pathlib import Path

from agent.mllm_service.service import QwenVLService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-VL 3B locally")
    parser.add_argument("image", type=Path, help="Path to an input image, e.g. test.jpg")
    parser.add_argument(
        "--prompt",
        default="你看到了什么?",
        help="Text prompt to send to the model",
    )
    parser.add_argument(
        "--model-repo",
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="ModelScope repo path or a local directory with the weights",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Assume model_repo already exists locally and skip ModelScope download",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"Image {args.image} not found")
    try:
        service = QwenVLService(
            model_repo=args.model_repo,
            download_with_modelscope=not args.no_download,
        )
    except ImportError as exc:  # pragma: no cover - requires heavy deps
        raise SystemExit(
            "Qwen 依赖未安装，请先执行 pip install -r requirements-qwen.txt"
        ) from exc
    response = service.infer(args.prompt, [args.image])
    print("--- Qwen2.5-VL 3B Response ---")
    print(response["answer"])


if __name__ == "__main__":
    main()
