#!/usr/bin/env python3
"""
정면 테스트 영상으로 '시스템 기준' 성능을 잰다 (판정 규칙·프레임 투표·알림까지 실제 데모와 같은 코드).

영상 이름 규칙:  <정답클래스>_<번호>.mp4
  - kickboard / balance / skateboard / bicycle  : PM 영상 → 알림이 울려야 함
  - wheelchair / stroller / suitcase / none     : PM 없는 영상 → 알림이 울리면 오알림

사용:
  python3 eval_videos.py --model ~/pm_train/pm9_v7/weights/best.pt --videos ~/datasets/test_front2
  (평일 기준. --day weekend 로 바꿀 수 있음)
"""
import argparse
import collections
import contextlib
import glob
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
PM = {"kickboard": 0, "balance": 1, "skateboard": 2, "bicycle": 3}
SAFE = {"wheelchair": 4, "stroller": 6, "suitcase": 7, "none": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--day", default="weekday")
    ap.add_argument("--stride", type=int, default=1, help="N 프레임마다 1장만 분석 (빠른 확인용)")
    ap.add_argument("--conf", type=float, default=None, help="확신도 기준 (기본: config.json 의 score_threshold)")
    ap.add_argument("--out", default=None, help="결과 json 경로")
    ap.add_argument("--N", type=int, default=None, help="프레임 투표 창 크기 (기본: config.json)")
    ap.add_argument("--M", type=int, default=None, help="확정에 필요한 같은 판정 수 (N=M=1 이면 투표 없음)")
    a = ap.parse_args()

    sys.argv = ["x"]
    spec = importlib.util.spec_from_file_location("pm9", HERE / "pm9_async.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    from common.base.i_processor import DetectionResult
    from ultralytics import YOLO
    det = YOLO(os.path.expanduser(a.model), task="detect")
    cfg = json.load(open(HERE / "config.json"))
    conf = a.conf if a.conf is not None else cfg.get("score_threshold", 0.25)
    cfg.setdefault("vote", {})
    if a.N is not None:
        cfg["vote"]["N"] = a.N
    if a.M is not None:
        cfg["vote"]["M"] = a.M

    rows = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.videos), "*.mp4"))):
        name = Path(f).stem
        cls = name.split("_")[0]
        if cls not in PM and cls not in SAFE:
            continue
        target = PM.get(cls, SAFE.get(cls))
        vis = m.PMVisualizer(m.BikeCalendar(cfg, a.day), cfg.get("vote"))
        alerts = []
        m.alert.notify = lambda lv, dev, tid, ts, image=None, box=None: alerts.append((lv, dev))
        cap = cv2.VideoCapture(f); n = fr = hit = 0
        with contextlib.redirect_stdout(io.StringIO()):
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                n += 1
                if n % a.stride:
                    continue
                r = det(im, verbose=False, conf=conf)[0]
                cl = [int(x) for x in r.boxes.cls.tolist()]
                fr += 1
                hit += (target is not None and target in cl)
                vis.visualize(im, [DetectionResult(box=x.xyxy[0].tolist(), confidence=float(x.conf), class_id=int(x.cls))
                                   for x in r.boxes])
        rows.append((name, cls, 100 * hit / max(fr, 1) if target is not None else None, alerts))

    print(f"\n모델: {a.model}  ({a.day})")
    print(f"{'영상':26s} {'정답':10s} {'탐지율':>7s}  알림")
    for name, cls, rate, al in rows:
        r = f"{rate:6.1f}%" if rate is not None else "    -  "
        print(f"{name:26s} {cls:10s} {r}  {[d.split()[0] for _, d in al]}")
    pm_rows = [r for r in rows if r[1] in PM]
    safe_rows = [r for r in rows if r[1] in SAFE]
    caught = sum(1 for r in pm_rows if r[3])
    fa = sum(len(r[3]) for r in safe_rows)
    fa_videos = sum(1 for r in safe_rows if r[3])
    print("\n=== 시스템 기준 요약 ===")
    print(f"PM 영상에서 알림이 울린 비율 : {caught}/{len(pm_rows)} ({100 * caught / max(1, len(pm_rows)):.0f}%)")
    print(f"PM 없는 영상의 오알림        : 총 {fa}회, {fa_videos}/{len(safe_rows)}개 영상")
    by = collections.defaultdict(list)
    for name, cls, rate, al in rows:
        if rate is not None:
            by[cls].append(rate)
    print("클래스별 평균 탐지율         :", {k: round(sum(v) / len(v), 1) for k, v in by.items()})
    out = {"model": a.model, "day": a.day, "conf": conf, "vote": cfg.get("vote"), "pm_alert_rate": caught / max(1, len(pm_rows)), "false_alarms": fa,
           "false_alarm_videos": fa_videos, "rows": [{"video": n, "class": c, "rate": r, "alerts": al} for n, c, r, al in rows]}
    jp = Path(a.out) if a.out else HERE / f"eval_videos_{Path(a.model).parent.parent.name or Path(a.model).stem}.json"
    json.dump(out, open(jp, "w"), ensure_ascii=False, indent=1)
    print("저장:", jp)


if __name__ == "__main__":
    main()
