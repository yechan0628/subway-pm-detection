#!/usr/bin/env python3
"""
지하철 PM 반입 감지 - 9클래스 탐지(DEEPX NPU, async) + 전기자전거 2단계 분류 + 판정 규칙

사용 예:
  python3 pm9_async.py --model pm9.dxnn --video test.mp4                 # 오늘 날짜로 자동 판단
  python3 pm9_async.py --model pm9.dxnn --video test.mp4 --day weekend   # 주말로 강제 (시연용)
  python3 pm9_async.py --model pm9.dxnn --video test.mp4 --day holiday   # 공휴일로 강제
  python3 pm9_async.py --model pm9.dxnn --video test.mp4 --day weekday   # 평일로 강제

자전거 허용 규칙은 config.json 의 "bicycle_rule", "extra_holidays", "removed_holidays" 로 바꾼다.
  python3 pm9_async.py --model pm9.dxnn --camera 0

dx_app 위치가 다르면: export DX_APP_PY=<dx_app>/src/python_example
"""
import os
import sys
import json
import time
import datetime
from pathlib import Path

import cv2
import numpy as np

DX_APP_PY = os.environ.get(
    "DX_APP_PY",
    str(Path.home() / "dx-all-suite/dx-runtime/dx_app/src/python_example"),
)
sys.path.insert(0, DX_APP_PY)

from common.base import IDetectionFactory
from common.processors import LetterboxPreprocessor, YOLOv8Postprocessor
from common.runner import AsyncRunner, parse_common_args

HERE = Path(__file__).resolve().parent
LABELS = ["kickboard", "balance_board", "skateboard", "bicycle", "wheelchair",
          "person", "stroller", "suitcase", "folding_cart"]

# ── 판정 등급 (BGR 색) ─────────────────────────────────────────────
# DANGER=위험(빨강 실선) / CHECK=확인 필요(빨강 점선) / ALLOWED=조건부 허용(초록, 2차 분류 결과로만) / NORMAL=정상(회색)
DANGER, CHECK, ALLOWED, NORMAL = "DANGER", "CHECK", "ALLOWED", "NORMAL"
COLOR = {DANGER: (0, 0, 255), CHECK: (0, 0, 255), ALLOWED: (0, 180, 0), NORMAL: (160, 160, 160)}
RANK = {DANGER: 3, CHECK: 2, ALLOWED: 1, NORMAL: 0}

# 기획서 판정표 (자전거는 아래 judge()에서 요일·2단계 분류로 결정)
RULE = {
    "kickboard": DANGER,
    "balance_board": DANGER,
    "skateboard": CHECK,
    "wheelchair": NORMAL,     # 항상 허용 (전동휠체어 포함)
    "person": NORMAL,
    "stroller": NORMAL,
    "suitcase": NORMAL,
    "folding_cart": NORMAL,
}
EBIKE_THRESHOLD = 0.7   # 전기자전거 확률이 이 이상이면 전기로 본다


class EbikeClassifier:
    """자전거 크롭 → 일반(bicycle) / 전기(electric_bicycle). CPU onnxruntime."""

    def __init__(self, path):
        self.sess = None
        try:
            import onnxruntime as ort
            if Path(path).exists():
                self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                self.inp = self.sess.get_inputs()[0].name
        except ImportError:
            print("[PM] onnxruntime 없음 → 2단계 분류 끔 (pip install onnxruntime)")

    def __call__(self, crop):
        """전기자전거 확률(0~1). 분류기가 없으면 None."""
        if self.sess is None or crop.size == 0:
            return None
        h, w = crop.shape[:2]
        s = 224 / min(h, w)
        img = cv2.resize(crop, (max(224, round(w * s)), max(224, round(h * s))))
        y0, x0 = (img.shape[0] - 224) // 2, (img.shape[1] - 224) // 2
        img = img[y0:y0 + 224, x0:x0 + 224, ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(img.transpose(2, 0, 1)[None])
        prob = self.sess.run(None, {self.inp: x})[0][0]   # [bicycle, electric_bicycle]
        return float(prob[1])


class BikeCalendar:
    """지금 자전거(일반) 휴대 승차가 허용되는 시간인지 판단한다.

    기본 규칙 (서울교통공사 1~8호선): 평일 금지, 주말·공휴일 허용.
    - 공휴일: holidays 패키지의 한국 공휴일(설·추석·대체공휴일 포함) + config 의 extra_holidays
    - config 의 removed_holidays 에 있는 날짜는 공휴일에서 뺀다
    - allow_weekday_hours: [10, 16] 처럼 주면 평일 그 시간대도 허용 (예: 7호선, 향후 확장)
    """

    def __init__(self, config: dict, force: str = "auto"):
        rule = config.get("bicycle_rule", {})
        self.allow_weekend = rule.get("allow_weekend", True)
        self.allow_holiday = rule.get("allow_holiday", True)
        self.weekday_hours = rule.get("allow_weekday_hours")      # None 또는 [시작, 끝]
        self.extra = {datetime.date.fromisoformat(d) for d in config.get("extra_holidays", [])}
        self.removed = {datetime.date.fromisoformat(d) for d in config.get("removed_holidays", [])}
        self.force = force
        try:
            import holidays
            self.kr = holidays.KR(language="ko")
        except Exception:
            print("[PM] holidays 패키지 없음 → 공휴일은 extra_holidays 만 사용 (pip install holidays)")
            self.kr = {}
        self._cache = (0.0, None)

    def holiday_name(self, d):
        if d in self.removed:
            return None
        if d in self.extra:
            return "지정 공휴일"
        return self.kr.get(d) if hasattr(self.kr, "get") else None

    def status(self):
        """(자전거 허용 여부, 화면 표시 문구). 1분마다 다시 계산한다."""
        t, cached = self._cache
        if cached is not None and time.time() - t < 60:
            return cached
        if self.force == "weekday":
            res = (False, "weekday")
        elif self.force == "weekend":
            res = (True, "weekend")
        elif self.force == "holiday":
            res = (True, "holiday")
        else:
            now = datetime.datetime.now()
            name = self.holiday_name(now.date())
            if name and self.allow_holiday:
                res = (True, "holiday")
            elif now.weekday() >= 5 and self.allow_weekend:
                res = (True, "weekend")
            elif self.weekday_hours and self.weekday_hours[0] <= now.hour < self.weekday_hours[1]:
                res = (True, f"weekday {self.weekday_hours[0]}-{self.weekday_hours[1]}h")
            else:
                res = (False, "weekday")
        self._cache = (time.time(), res)
        return res


class PMVisualizer:
    """박스마다 판정을 붙여 그린다. 화면 위에 최종 판정(가장 높은 등급)을 표시."""

    def __init__(self, calendar):
        self.cal = calendar
        self.ebike = EbikeClassifier(HERE / "ebike_cls.onnx")
        self._last_t = None      # 직전 프레임을 그린 시각
        self._fps = 0.0          # 화면에 표시할 FPS (지수이동평균)

    def _tick_fps(self):
        """화면에 실제로 그려지는 프레임 속도 = 전체 파이프라인(읽기~추론~판정~그리기) 처리량."""
        now = time.perf_counter()
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                inst = 1.0 / dt
                self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_t = now
        return self._fps

    def judge(self, name, image, box):
        if name != "bicycle":
            return RULE.get(name, NORMAL), name
        allowed, _ = self.cal.status()
        if not allowed:
            return DANGER, "bicycle"            # 허용 시간 아님: 일반·전기 모두 반입 불가
        x1, y1, x2, y2 = box
        p = self.ebike(image[max(0, y1):y2, max(0, x1):x2])
        if p is None:
            return CHECK, "bicycle"             # 주말 + 분류기 없음 → 확인 필요
        if p >= EBIKE_THRESHOLD:
            return DANGER, f"e-bike {p:.2f}"    # 주말이라도 전기자전거는 금지
        if p <= 1 - EBIKE_THRESHOLD:
            return ALLOWED, f"bicycle {1 - p:.2f}"  # 2차: 일반 자전거 + 허용 시간 → 조건부 허용
        return CHECK, f"bicycle? {p:.2f}"       # 애매하면 역무원 확인

    @staticmethod
    def _dashed_rect(img, p1, p2, color, t=2, dash=12):
        (x1, y1), (x2, y2) = p1, p2
        for x in range(x1, x2, dash * 2):
            cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, t)
            cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, t)
        for y in range(y1, y2, dash * 2):
            cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, t)
            cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, t)

    def visualize(self, image, results):
        out = image.copy()
        H, W = out.shape[:2]
        worst = NORMAL
        for det in results:
            x1, y1, x2, y2 = [int(v) for v in det.box]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
            name = LABELS[det.class_id] if det.class_id < len(LABELS) else str(det.class_id)
            level, text = self.judge(name, image, (x1, y1, x2, y2))
            if RANK[level] > RANK[worst]:
                worst = level
            color = COLOR[level]
            if level == CHECK:
                self._dashed_rect(out, (x1, y1), (x2, y2), color)
            else:
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{text} {det.confidence:.2f} [{level}]" if name == text else f"{text} [{level}]"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ly = y1 - 6 if y1 - 6 > th else y1 + th + 6
            cv2.rectangle(out, (x1, ly - th - 4), (x1 + tw + 4, ly + 2), color, cv2.FILLED)
            cv2.putText(out, label, (x1 + 2, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        # 화면 상단 최종 판정 배너
        banner = f"{worst}  ({self.cal.status()[1]})"
        cv2.rectangle(out, (0, 0), (W, 34), COLOR[worst], cv2.FILLED)
        cv2.putText(out, banner, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # 오른쪽 위 실시간 FPS (발표 요구사항: FPS 표시 필수)
        fps_txt = f"FPS {self._tick_fps():5.1f} | NPU DX-M1"
        (fw, fh), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(out, (W - fw - 16, 0), (W, 34), (0, 0, 0), cv2.FILLED)
        cv2.putText(out, fps_txt, (W - fw - 8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return out


class PMFactory(IDetectionFactory):
    """YOLO11 출력 [1, 4+9, 8400]은 YOLOv8 후처리와 형식이 같다."""

    def __init__(self, calendar, config: dict = None):
        self.cal = calendar
        self.config = {"num_classes": len(LABELS), **(config or {})}

    def create_preprocessor(self, input_width, input_height):
        return LetterboxPreprocessor(input_width, input_height)

    def create_postprocessor(self, input_width, input_height):
        return YOLOv8Postprocessor(input_width, input_height, self.config)

    def create_visualizer(self):
        return PMVisualizer(self.cal)

    def get_model_name(self):
        return "pm9_yolo11n"

    def get_task_type(self):
        return "object_detection"


def main():
    # --day 는 dx_app 공통 인자에 없으므로 먼저 떼어 낸다
    force = "auto"
    if "--day" in sys.argv:
        i = sys.argv.index("--day")
        force = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    assert force in ("auto", "weekday", "weekend", "holiday"), "--day 는 weekday / weekend / holiday"
    args = parse_common_args("PM Detection (9cls) Async + E-bike classifier")
    if args.config is None:
        args.config = str(HERE / "config.json")
    try:
        cfg = json.load(open(args.config, encoding="utf-8"))
    except Exception:
        cfg = {}
    cal = BikeCalendar(cfg, force)
    allowed, label = cal.status()
    today = datetime.date.today()
    print(f"[PM] 오늘 {today} ({'월화수목금토일'[today.weekday()]}) · 공휴일: {cal.holiday_name(today) or '아님'}")
    print(f"[PM] 판정 기준: {label} → 일반 자전거 {'허용(전기자전거만 금지)' if allowed else '금지'}")
    AsyncRunner(PMFactory(cal)).run(args)


if __name__ == "__main__":
    main()
