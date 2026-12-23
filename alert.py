"""
알림 전송 모듈. pm9_async.py 가 위험/확인 필요가 '확정'될 때 notify() 를 부른다.
(프레임 투표·같은 물체 중복 방지·대기 시간은 pm9_async.py 쪽에서 이미 처리됨)

어디로 보낼지는 같은 폴더의 alert.env 로 정한다 (코드에 비밀값을 쓰지 않는다):

    ALERT_BACKEND=telegram          # telegram / discord / console
    ALERT_PLACE=3번 출구 광폭 개찰구
    TELEGRAM_TOKEN=123456:ABC...    # BotFather 가 준 봇 토큰
    TELEGRAM_CHAT_ID=987654321      # 받을 사람(또는 단체방) ID
    DISCORD_WEBHOOK=https://discord.com/api/webhooks/...

alert.env 가 없거나 값이 비어 있으면 터미널에만 출력한다.
"""
import io
import json
import os
import threading
import urllib.request
import uuid
from pathlib import Path

import cv2

LEVEL_KO = {"DANGER": "🚨 위험", "CHECK": "⚠️ 확인 필요"}
DEVICE_KO = {"kickboard": "전동킥보드", "balance_board": "전동휠·밸런스보드", "skateboard": "스케이트보드",
             "bicycle": "자전거", "e-bike": "전기자전거"}


def _load_env(path=Path(__file__).with_name("alert.env")):
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


ENV = _load_env()
BACKEND = ENV.get("ALERT_BACKEND", "console").lower()
PLACE = ENV.get("ALERT_PLACE", "개찰구 카메라")


def _multipart(fields, file_field, filename, data, mime="image/jpeg"):
    """표준 라이브러리만으로 multipart/form-data 본문을 만든다 (requests 없이 동작)."""
    b = uuid.uuid4().hex
    buf = io.BytesIO()
    for k, v in fields.items():
        buf.write(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    buf.write(f"--{b}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
              f"Content-Type: {mime}\r\n\r\n".encode())
    buf.write(data)
    buf.write(f"\r\n--{b}--\r\n".encode())
    return buf.getvalue(), f"multipart/form-data; boundary={b}"


def _post(url, body, ctype):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype, "User-Agent": "pm-gate-alert"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status


def _send_telegram(text, jpg):
    tok, chat = ENV.get("TELEGRAM_TOKEN"), ENV.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        raise RuntimeError("alert.env 에 TELEGRAM_TOKEN / TELEGRAM_CHAT_ID 가 없음")
    if jpg is not None:
        body, ct = _multipart({"chat_id": chat, "caption": text}, "photo", "alert.jpg", jpg)
        return _post(f"https://api.telegram.org/bot{tok}/sendPhoto", body, ct)
    body = json.dumps({"chat_id": chat, "text": text}).encode()
    return _post(f"https://api.telegram.org/bot{tok}/sendMessage", body, "application/json")


def _send_discord(text, jpg):
    hook = ENV.get("DISCORD_WEBHOOK")
    if not hook:
        raise RuntimeError("alert.env 에 DISCORD_WEBHOOK 이 없음")
    if jpg is not None:
        body, ct = _multipart({"content": text}, "file", "alert.jpg", jpg)
        return _post(hook, body, ct)
    return _post(hook, json.dumps({"content": text}).encode(), "application/json")


SENDERS = {"telegram": _send_telegram, "discord": _send_discord}


def _worker(text, jpg):
    try:
        status = SENDERS[BACKEND](text, jpg)
        print(f"[ALERT] {BACKEND} 전송 완료 ({status})", flush=True)
    except Exception as e:                       # 전송 실패해도 탐지는 계속
        print(f"[ALERT] {BACKEND} 전송 실패: {e}", flush=True)


def notify(level, device, track_id, time_str, image=None, box=None):
    """level: DANGER/CHECK, device: kickboard 등, image: 원본 프레임(BGR), box: (x1,y1,x2,y2)"""
    guess = DEVICE_KO.get(device.split()[0], device)
    text = (f"{LEVEL_KO.get(level, level)} · 이동장치 감지 ({guess} 추정)\n"
            f"{time_str} · {PLACE} · 추적 #{track_id}")
    print(f"[ALERT] {text.replace(chr(10), ' | ')}", flush=True)
    if BACKEND not in SENDERS:
        return
    jpg = None
    if image is not None and box is not None:
        x1, y1, x2, y2 = box
        h, w = image.shape[:2]
        px, py = int((x2 - x1) * 0.3), int((y2 - y1) * 0.3)          # 주변을 조금 넓혀 자른다
        crop = image[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        if crop.size:
            ok, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            jpg = enc.tobytes() if ok else None
    threading.Thread(target=_worker, args=(text, jpg), daemon=True).start()   # 탐지를 멈추지 않게 별도 스레드
