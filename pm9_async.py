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
from collections import deque

DX_APP_PY = os.environ.get(
    "DX_APP_PY",
    str(Path.home() / "dx-all-suite/dx-runtime/dx_app/src/python_example"),
)
sys.path.insert(0, DX_APP_PY)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alert  # noqa: E402  (같은 폴더의 alert.py)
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


class VoteTracker:
    """프레임 투표(기획서 규칙 2): 같은 물체를 IoU로 이어 붙이고(추적),
    최근 N프레임 중 M프레임 이상 같은 판정이 나와야 그 판정을 '확정'한다."""

    def __init__(self, n=7, m=5, iou_th=0.3, max_miss=5):
        self.n, self.m, self.iou_th, self.max_miss = n, m, iou_th, max_miss
        self.tracks = {}          # id -> dict(box, hist, miss, confirmed, alerted, ebike)
        self.next_id = 1

    @staticmethod
    def _iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    def update(self, boxes):
        """boxes: 이번 프레임의 기기 박스 목록 → 각 박스에 붙은 track id 목록."""
        ids = [None] * len(boxes)
        pairs = sorted(((self._iou(b, t["box"]), i, tid) for i, b in enumerate(boxes)
                        for tid, t in self.tracks.items()), reverse=True)
        used_t, used_b = set(), set()
        for iou, i, tid in pairs:
            if iou < self.iou_th:
                break
            if i in used_b or tid in used_t:
                continue
            ids[i] = tid; used_b.add(i); used_t.add(tid)
        for i, b in enumerate(boxes):
            if ids[i] is None:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {"box": b, "hist": deque(maxlen=self.n), "names": deque(maxlen=self.n),
                                    "miss": 0, "confirmed": None, "alerted": set(), "ebike": None}
                ids[i] = tid
            self.tracks[ids[i]]["box"] = b
            self.tracks[ids[i]]["miss"] = 0
        for tid in list(self.tracks):
            if tid not in ids:
                self.tracks[tid]["miss"] += 1
                if self.tracks[tid]["miss"] > self.max_miss:
                    del self.tracks[tid]
        return ids

    def name_vote(self, tid, name):
        """이번 프레임 이름을 넣고, 최근 N프레임에서 가장 많이 나온 이름을 돌려준다 (이름 흔들림 방지)."""
        names = self.tracks[tid]["names"]
        names.append(name)
        return max(set(names), key=lambda n: (sum(1 for x in names if x == n), n == name))

    def vote(self, tid, level):
        """이번 프레임 판정을 넣고, 확정 판정(없으면 None)과 득표 수를 돌려준다."""
        t = self.tracks[tid]
        t["hist"].append(level)
        for lv in (DANGER, CHECK, ALLOWED, NORMAL):        # 심각한 판정부터 (위험 우선)
            if sum(1 for h in t["hist"] if h == lv) >= self.m:
                t["confirmed"] = lv
                return lv, self.m
        best = max((DANGER, CHECK, ALLOWED, NORMAL), key=lambda lv: sum(1 for h in t["hist"] if h == lv))
        return t["confirmed"], sum(1 for h in t["hist"] if h == best)


class PMVisualizer:
    """박스마다 판정을 붙여 그린다. 화면 위에 최종 판정(가장 높은 등급)을 표시."""

    def __init__(self, calendar, vote_cfg=None):
        self.cal = calendar
        v = vote_cfg or {}
        self.tracker = VoteTracker(v.get("N", 7), v.get("M", 5), v.get("iou", 0.2), v.get("max_miss", 15))
        self.cooldown = v.get("cooldown_sec", 30)
        self.edge = v.get("edge_margin", 0.02)    # 화면 테두리에 닿은(잘려 보이는) 박스는 판정 보류   # 같은 기기 종류·같은 판정 알림은 이 시간 안에 다시 보내지 않음
        self._last_alert = {}
        self.ebike = EbikeClassifier(HERE / "models" / "ebike_cls.onnx")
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


    # 같은 물체를 두 이름으로 잡은 경우 정리 (예: 휠체어 하나를 휠체어+밸런스보드로 동시에 탐지)
    # - 두 박스가 거의 같은 자리(IoU >= 0.6)이고
    # - '허용 기기'(휠체어·유모차, 또는 자전거) 쪽 확신도가 더 높을 때만 위험 기기 박스를 지운다.
    # 진짜 킥보드는 다른 자리에 있거나 확신도가 더 높으므로 그대로 남는다 (위험 우선 원칙 유지).
    SUPPRESS = {"kickboard": ("wheelchair", "stroller", "bicycle"),
                "balance_board": ("wheelchair", "stroller"),
                "skateboard": ("wheelchair", "stroller", "bicycle", "suitcase")}
    SUPPRESS_IOU = 0.6

    def _suppress_overlaps(self, dets):
        keep = []
        for i, (name, conf, box) in enumerate(dets):
            hosts = self.SUPPRESS.get(name)
            drop = False
            if hosts:
                for j, (n2, c2, b2) in enumerate(dets):
                    if j != i and n2 in hosts and c2 > conf and VoteTracker._iou(box, b2) >= self.SUPPRESS_IOU:
                        drop = True
                        break
            if not drop:
                keep.append((name, conf, box))
        return keep

    def visualize(self, image, results):
        out = image.copy()
        H, W = out.shape[:2]
        worst = NORMAL
        dets = []
        for det in results:
            x1, y1, x2, y2 = [int(v) for v in det.box]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
            name = LABELS[det.class_id] if det.class_id < len(LABELS) else str(det.class_id)
            dets.append((name, det.confidence, (x1, y1, x2, y2)))
        dets = self._suppress_overlaps(dets)
        # 사람은 투표 대상이 아님(항상 정상). 기기만 추적·투표한다.
        dev = [d for d in dets if d[0] != "person"]
        ids = self.tracker.update([d[2] for d in dev])
        for name, conf, (x1, y1, x2, y2) in [d for d in dets if d[0] == "person"]:
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOR[NORMAL], 1)
        for (name, conf, (x1, y1, x2, y2)), tid in zip(dev, ids):
            shown = self.tracker.name_vote(tid, name)   # 표시·알림용 이름은 최근 N프레임 다수결 (판정은 프레임별 이름으로)
            mx, my = self.edge * W, self.edge * H
            # 아래쪽은 제외: 다가오는 사람의 발밑·끌고 오는 기기는 아래 끝에 걸치기 쉬움
            at_edge = self.edge > 0 and (x1 <= mx or y1 <= my or x2 >= W - 1 - mx)
            t = self.tracker.tracks[tid]
            if at_edge:
                # 잘려 보이는 물체: 이번 프레임은 투표하지 않고, 이미 확정된 판정이 있으면 그대로 보여 준다
                level, text = (t["confirmed"] or NORMAL), name
                confirmed, votes = t["confirmed"], sum(1 for _ in t["hist"])
            else:
                level, text = self.judge(name, image, (x1, y1, x2, y2))
                confirmed, votes = self.tracker.vote(tid, level)
            if confirmed is None:      # 아직 확정 전: 얇은 회색 점선
                self._dashed_rect(out, (x1, y1), (x2, y2), COLOR[NORMAL], 1, 6)
                label = f"#{tid} {text} ({'edge' if at_edge else str(votes) + '/' + str(self.tracker.m)})"
                color = COLOR[NORMAL]
            else:
                if RANK[confirmed] > RANK[worst]:
                    worst = confirmed
                color = COLOR[confirmed]
                if confirmed == CHECK:
                    self._dashed_rect(out, (x1, y1), (x2, y2), color)
                else:
                    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                label = f"#{tid} {(shown if text == name else text)} {conf:.2f} [{confirmed}]"
                t = self.tracker.tracks[tid]
                if confirmed in (DANGER, CHECK) and confirmed not in t["alerted"]:
                    t["alerted"].add(confirmed)      # 같은 물체·같은 판정은 한 번만
                    key = (shown, confirmed); now = time.time()
                    if now - self._last_alert.get(key, 0) >= self.cooldown:   # 같은 종류 알림 대기 시간
                        self._last_alert[key] = now
                        # 알림 연결 지점: 실제 전송은 alert.py (텔레그램/디스코드는 alert.env 로 선택)
                        alert.notify(confirmed, text if text != name else shown, tid, f"{datetime.datetime.now():%m/%d %H:%M:%S}",
                                     image, (x1, y1, x2, y2))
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
        return PMVisualizer(self.cal, self.config.get("vote"))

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
