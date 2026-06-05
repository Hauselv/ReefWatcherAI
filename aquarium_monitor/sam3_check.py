from __future__ import annotations

import argparse
import time
from pathlib import Path

from .config import load_config
from .sam3 import detect_with_sam3, normalize_prompts, sam3_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the local SAM3 setup.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--image", help="Optional image below data/ to run a smoke preview")
    parser.add_argument("--prompt", action="append", help="Text prompt. Can be passed multiple times.")
    args = parser.parse_args()

    config = load_config(args.config)
    prompts = normalize_prompts(args.prompt or config.model.sam3_prompts)
    model_config = config.model.model_copy(update={"sam3_enabled": True, "sam3_prompts": prompts})
    status = sam3_status(model_config)

    print(f"dependency_available: {status.dependency_available}")
    print(f"ready: {status.available}")
    print(f"reason: {status.reason}")
    print(f"model_path: {status.model_path or '-'}")
    print(f"device: {status.device}")
    print(f"prompts: {', '.join(status.prompts)}")

    if not args.image:
        raise SystemExit(0 if status.available else 2)
    if not status.available:
        raise SystemExit(2)

    started_at = time.perf_counter()
    boxes, confidence = detect_with_sam3(Path(args.image), model_config, prompts)
    elapsed = time.perf_counter() - started_at
    print(f"preview_boxes: {len(boxes)}")
    print(f"preview_confidence: {confidence:.3f}")
    print(f"preview_seconds: {elapsed:.2f}")


if __name__ == "__main__":
    main()
