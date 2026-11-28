#!/usr/bin/env python3
"""
PM 반입 감지(3클래스: danger/safe/normal) - DEEPX 비동기 추론

사용 예:
  python3 pm_async.py --model best.dxnn --camera 0
  python3 pm_async.py --model best.dxnn --video test.mp4
  python3 pm_async.py --model best.dxnn --video test.mp4 --no-display   # FPS만 측정

dx_app 위치가 다르면: export DX_APP_PY=<dx_app>/src/python_example
"""
import os
import sys
from pathlib import Path

DX_APP_PY = os.environ.get(
    "DX_APP_PY",
    str(Path.home() / "dx-all-suite/dx-runtime/dx_app/src/python_example"),
)
sys.path.insert(0, DX_APP_PY)

from common.base import IDetectionFactory
from common.processors import LetterboxPreprocessor, YOLOv8Postprocessor
from common.visualizers import DetectionVisualizer
from common.runner import AsyncRunner, parse_common_args

LABELS = ["danger", "safe", "normal"]


class PMFactory(IDetectionFactory):
    """YOLO11n(출력 [1, 4+3, 8400])은 YOLOv8 후처리와 형식이 같다."""

    def __init__(self, config: dict = None):
        self.config = {"num_classes": len(LABELS), **(config or {})}

    def create_preprocessor(self, input_width, input_height):
        return LetterboxPreprocessor(input_width, input_height)

    def create_postprocessor(self, input_width, input_height):
        return YOLOv8Postprocessor(input_width, input_height, self.config)

    def create_visualizer(self):
        return DetectionVisualizer(custom_labels=LABELS)

    def get_model_name(self):
        return "pm_yolo11n"

    def get_task_type(self):
        return "object_detection"


def main():
    args = parse_common_args("PM Detection Async Inference")
    if args.config is None:
        args.config = str(Path(__file__).with_name("config.json"))
    AsyncRunner(PMFactory()).run(args)


if __name__ == "__main__":
    main()
