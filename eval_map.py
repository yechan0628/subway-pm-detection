#!/usr/bin/env python3
"""
양자화 정확도 비교: 같은 검증 사진을 ONNX(FP32)와 DXNN(INT8, NPU)으로 돌려 mAP 를 잰다.

전처리(Letterbox)와 후처리(YOLOv8Postprocessor, NMS)는 dx_app 의 것을 그대로 쓰고
추론 엔진만 바꾸므로, 두 결과의 차이 = 양자화(INT8) + NPU 컴파일에 의한 차이다.

사용 예 (라즈베리파이):
  python3 eval_map.py --backend dxnn --model pm9.dxnn --data val_eval
  python3 eval_map.py --backend onnx --model pm9.onnx --data val_eval
  # 노트북에서도 onnx 는 돌릴 수 있다 (dx_app 소스만 있으면 됨)

--data 폴더 구조:  images/*.jpg, labels/*.txt (YOLO 형식)
결과: 터미널 표 + <model>_<backend>_map.json
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DX_APP_PY = os.environ.get("DX_APP_PY", str(Path.home() / "dx-all-suite/dx-runtime/dx_app/src/python_example"))
sys.path.insert(0, DX_APP_PY)
from common.processors import LetterboxPreprocessor, YOLOv8Postprocessor  # noqa: E402

LABELS = ["kickboard", "balance_board", "skateboard", "bicycle", "wheelchair",
          "person", "stroller", "suitcase", "folding_cart"]
IOU_STEPS = np.arange(0.5, 0.96, 0.05)


class OnnxEngine:
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0]
        self.h, self.w = self.inp.shape[2], self.inp.shape[3]

    def run(self, img_rgb_hwc_uint8):
        x = img_rgb_hwc_uint8.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return self.s.run(None, {self.inp.name: x})


class DxnnEngine:
    def __init__(self, path):
        from dx_engine import InferenceEngine
        self.ie = InferenceEngine(path)
        info = self.ie.get_input_tensors_info()[0]
        shape = info["shape"]
        self.dtype = info.get("dtype", np.uint8)
        if shape[-1] in (1, 3, 4):
            self.h, self.w, self.nchw = shape[1], shape[2], False
        else:
            self.h, self.w, self.nchw = shape[2], shape[3], True

    def run(self, img_rgb_hwc_uint8):
        x = img_rgb_hwc_uint8
        if self.dtype == np.float32:
            x = x.astype(np.float32) / 255.0
        if self.nchw:
            x = np.transpose(x, (2, 0, 1))
        return self.ie.run([np.ascontiguousarray(x)])


def iou_matrix(a, b):
    """a: [N,4], b: [M,4] (x1,y1,x2,y2) → [N,M]"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def ap_from_pr(tp, conf, n_gt):
    """all-point interpolated AP (COCO 101점 대신 연속 면적)."""
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    order = np.argsort(-conf)
    tp = tp[order]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["onnx", "dxnn"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="images/ 와 labels/ 가 있는 폴더")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N장만 (빠른 확인용)")
    a = ap.parse_args()

    eng = OnnxEngine(a.model) if a.backend == "onnx" else DxnnEngine(a.model)
    pre = LetterboxPreprocessor(eng.w, eng.h)
    post = YOLOv8Postprocessor(eng.w, eng.h, {"num_classes": len(LABELS), "score_threshold": a.conf,
                                              "conf_threshold": a.conf, "nms_threshold": a.nms})

    files = sorted(glob.glob(f"{a.data}/images/*"))
    if a.limit:
        files = files[:a.limit]
    # 클래스별: (tp 배열[IoU 10단계], conf), GT 개수
    stats = {c: {"tp": [], "conf": [], "ngt": 0} for c in range(len(LABELS))}
    t_inf = 0.0
    for k, f in enumerate(files):
        im = cv2.imread(f)
        if im is None:
            continue
        H, W = im.shape[:2]
        lf = f"{a.data}/labels/{Path(f).stem}.txt"
        gt = []
        if os.path.exists(lf):
            for l in open(lf):
                p = l.split()
                if len(p) >= 5:
                    c, x, y, w, h = int(p[0]), *map(float, p[1:5])
                    gt.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        x, ctx = pre.process(im)
        t0 = time.time(); out = eng.run(x); t_inf += time.time() - t0
        dets = post.process(out, ctx)
        for c in range(len(LABELS)):
            g = np.array([b[1:] for b in gt if b[0] == c]).reshape(-1, 4)
            d = [d for d in dets if d.class_id == c]
            stats[c]["ngt"] += len(g)
            if not d:
                continue
            d.sort(key=lambda r: -r.confidence)
            db = np.array([r.box for r in d]); dc = np.array([r.confidence for r in d])
            iou = iou_matrix(db, g)
            tp = np.zeros((len(d), len(IOU_STEPS)))
            for j, th in enumerate(IOU_STEPS):
                used = set()
                for i in range(len(d)):
                    if iou.shape[1] == 0:
                        break
                    cand = [m for m in np.argsort(-iou[i]) if iou[i, m] >= th and m not in used]
                    if cand:
                        used.add(cand[0]); tp[i, j] = 1
            stats[c]["tp"].append(tp); stats[c]["conf"].append(dc)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(files)} 장 처리", flush=True)

    rows = []; m50 = []; m5095 = []
    for c in range(len(LABELS)):
        s = stats[c]
        if s["ngt"] == 0:
            continue
        tp = np.concatenate(s["tp"]) if s["tp"] else np.zeros((0, len(IOU_STEPS)))
        cf = np.concatenate(s["conf"]) if s["conf"] else np.zeros(0)
        aps = [ap_from_pr(tp[:, j], cf, s["ngt"]) for j in range(len(IOU_STEPS))]
        rows.append((LABELS[c], s["ngt"], aps[0], float(np.mean(aps))))
        m50.append(aps[0]); m5095.append(np.mean(aps))
    print(f"\n[{a.backend}] {a.model}  사진 {len(files)}장  추론 평균 {1000 * t_inf / max(1, len(files)):.1f} ms/장 (전·후처리 제외)")
    print(f"{'class':14s} {'GT':>6s} {'mAP50':>7s} {'mAP50-95':>9s}")
    for n, g, a50, a5095 in rows:
        print(f"{n:14s} {g:6d} {a50:7.3f} {a5095:9.3f}")
    print(f"{'all':14s} {sum(r[1] for r in rows):6d} {np.mean(m50):7.3f} {np.mean(m5095):9.3f}")
    out = {"backend": a.backend, "model": a.model, "images": len(files), "ms_per_image": 1000 * t_inf / max(1, len(files)),
           "mAP50": float(np.mean(m50)), "mAP50_95": float(np.mean(m5095)),
           "per_class": {n: {"gt": g, "mAP50": a50, "mAP50_95": a5095} for n, g, a50, a5095 in rows}}
    jp = f"{Path(a.model).stem}_{a.backend}_map.json"
    json.dump(out, open(jp, "w"), ensure_ascii=False, indent=1)
    print("저장:", jp)


if __name__ == "__main__":
    main()
