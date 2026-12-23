<div align="center">

# 🚇 지하철 PM 반입 감지 시스템

**개찰구 앞 카메라 영상에서 전동킥보드 같은 개인형 이동장치(PM)를 찾아, 반입 규정에 따라 판정하고 역무원에게 알린다.**
**Raspberry Pi 5 + DEEPX DX-M1 NPU에서 실시간(99~146 FPS)으로 동작한다.**

<img src="https://img.shields.io/badge/YOLO11n-Ultralytics-111F68" alt="YOLO11n">
<img src="https://img.shields.io/badge/NPU-DEEPX_DX--M1-0B4580" alt="DEEPX DX-M1">
<img src="https://img.shields.io/badge/Board-Raspberry_Pi_5-A22846?logo=raspberrypi&logoColor=white" alt="Raspberry Pi 5">
<img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/ONNX-INT8-005CED?logo=onnx&logoColor=white" alt="ONNX INT8">

<br>

<img src="docs/img/demo_pi.gif" width="760" alt="라즈베리파이 NPU에서 킥보드와 자전거를 감지하고 디스코드 알림이 오는 실제 화면">

<sub>실제 시연 녹화 (12/08, Raspberry Pi 5 + DX-M1, 원격 화면) — 오른쪽 위 실시간 FPS, 위험 확정 순간 디스코드 알림</sub>

</div>

> 한국항공대 온디바이스 AI(0596) 11팀 기말 프로젝트 (2026년 11~12월, 2인 팀).
> 저(이예찬)는 **데이터 정리 · 모델 학습(1~8차) · 실제 영상 평가**를 맡았고, 판정 로직·NPU 실행·알림 코드도 함께 만들었습니다.
> 진행 과정 전체는 **[docs/WORKLOG.md](docs/WORKLOG.md)** 에 정리했습니다.

## 배경

서울교통공사는 2026년 7월부터 전동킥보드·전기자전거·전동휠 등의 지하철 반입을 금지했지만, 현장 적발은 대부분 **개찰구를 통과한 뒤 열차 안에서** 이루어졌다. 개찰구 앞 카메라로 먼저 알아채는 것을 목표로 했다.

## 결과 한눈에

| 항목 | 결과 |
|---|---|
| 실제 영상 59개 판정 정확도 (PM 31 / PM 없음 28) | **98.3%** — PM 30/31 알림, 오알림 **0회** |
| 프레임 투표·기준값 조정 효과 (8차 모델) | 정확도 67.8% → 83.1% → **94.9%**, 오알림 30 → 12 → 1회 |
| NPU 처리 속도 (Async) | Sync 51.5 → **111.8 FPS (2.2배)**, 실제 영상 146.5 FPS, 주말(2차 분류 추가) 99 FPS ¹ |
| 위험 확정까지 걸리는 시간 | 최소 8프레임 — 카메라 30 FPS 기준 약 **0.27~0.4초** (12프레임 중 8번) |
| INT8 양자화 손실 | 같은 사진에서 노트북 FP32와 박스·확신도 차이 0.01~0.04 ² |
| 데이터 | 상품 사진 1,000장 → 실제 장면 **4,958장 · 9클래스**로 교체·정리 |

<img src="docs/img/results_59.png" width="860" alt="59개 영상 평가 결과">

<sub>¹ 속도와 시연 녹화는 같은 YOLO11n 구조인 4차 모델(`pm9.dxnn`)로 측정했다. 최종 120 epoch 모델은 구조·입력 크기가 같아 연산량이 같지만, 보드에서 따로 재지는 않았다.<br>
² 정성 비교다. 같은 검증 사진으로 FP32·INT8 mAP를 숫자로 비교하는 `eval_map.py`는 만들어 두었지만 보드 측정은 하지 못했다.</sub>

### 클래스별 탐지율 (59개 영상, 최종 모델)

해당 물체가 영상 프레임 중 몇 %에서 잡혔는지(확신도 0.55). 알림은 프레임 투표로 정하므로, 탐지율이 50% 안팎이어도 영상 단위로는 알림이 울린다.

| 클래스 | 7차 | **7차-120 (최종)** | 8차 | 판정 |
|---|---|---|---|---|
| 킥보드 | 51.9 | **58.9** | 66.4 | 위험 |
| 밸런스보드 | 40.7 | **42.0** | 47.2 | 위험 |
| 스케이트보드 | 60.8 | **64.7** | 58.6 | 확인 필요 |
| 자전거 | 80.4 | **76.7** | 82.2 | 평일 위험 / 주말 2차 분류 |
| 휠체어 | 82.7 | **68.9** | 67.0 | 정상 |
| 유모차 | 86.8 | **88.4** | 88.8 | 정상 |
| 캐리어 | 52.9 | **51.7** | 52.3 | 정상 |

- 가장 약한 클래스는 **밸런스보드(42%)** 다. 발밑에 낮게 깔리고 다리에 가려지는 경우가 많다.
- 8차는 킥보드·밸런스보드 탐지율이 더 높지만 스케이트보드가 떨어지고(64.7 → 58.6) 스케이트보드 영상 1개를 더 놓치고 오알림 1회가 생겨, 영상 판정 기준으로는 7차-120을 최종으로 골랐다.

### 실패 사례

<img src="docs/img/failure_cases.jpg" width="860" alt="놓친 롱보드와 자전거 오알림">

| | 무슨 일이 있었나 | 원인 추정 |
|---|---|---|
| 왼쪽 — **모든 모델이 놓친 영상** (`skateboard_7334717`) | 머리 뒤로 어깨에 걸친 롱보드. 최종 모델은 169프레임 동안 스케이트보드를 한 번도 0.55 넘게 잡지 못했다(최고 0.12). | 학습 데이터의 보드는 바닥에 있거나 손에 든 모습이 대부분이고, 바퀴만 보이는 뒷면·어깨 위 자세가 없다. |
| 오른쪽 — **7차 모델의 오알림** (`none_30767040`) | 손에 든 가늘고 긴 물체를 자전거(0.78)로 보고 위험으로 확정. 최종 모델에서는 사라졌다. | 바퀴·프레임 같은 가는 선 모양을 자전거 특징으로 과하게 배웠을 가능성. |

## 동작 구조

```
카메라/영상/RTSP
   │
   ▼
[전처리 Letterbox 640] → [NPU 추론 YOLO11n INT8 .dxnn] → [후처리 NMS]      ← dx_app Async 파이프라인
   │
   ▼  PMVisualizer (한 프레임)
 ① 겹침 정리 → ② IoU 추적 → ③ 이름 다수결 → ④ 가장자리 보류
 ⑤ judge(): 클래스 + 요일·공휴일 + (자전거면) 2차 분류 YOLO11n-cls(CPU)
 ⑥ 프레임 투표: 최근 12프레임 중 8번 같은 판정 → 확정
 ⑦ 확정 순간 alert.notify() → 텔레그램 / 디스코드 (별도 스레드)
```

| 판정 | 화면 | 대상 |
|---|---|---|
| 위험 | 빨강 실선 | 킥보드, 밸런스보드, 평일 자전거, 전기자전거 |
| 확인 필요 | 빨강 점선 | 스케이트보드(일반·전동 구분 불가), 일반·전기가 애매한 자전거 |
| 조건부 허용 | 초록 | 주말·공휴일 + 2차 분류에서 일반 자전거 |
| 정상 | 회색 | 사람, 휠체어, 유모차, 캐리어, 접이식 카트 |

- **자전거 규칙:** 서울교통공사 1~8호선 기준(평일 불가, 주말·공휴일 일반 자전거 허용, 전기자전거 상시 불가). 요일·공휴일은 파이 시계(Asia/Seoul) + `holidays` 패키지로 자동 판단.
- **전기자전거:** 일반 자전거와 겉모습이 거의 같아 1차 탐지 클래스에 넣지 않고, 자전거 박스만 잘라 2차 분류 모델로 구분한다(전기 확률 ≥ 0.7 위험, ≤ 0.3 허용, 사이는 확인 필요).

## 핵심 시행착오

| 시도 | 결과 | 배운 것 / 바꾼 것 |
|---|---|---|
| 상품 사진만으로 학습된 모델 | 실제 장면에서 화면 전체에 박스 하나 | 실제 장면 공개 데이터로 교체, 클래스를 기기 단위로 |
| 캐리어가 정답이자 배경인 라벨 | 캐리어 mAP50 0.108 | 빠진 박스 716개 추가 → 0.652 |
| 휠체어 클래스에 전동스쿠터 섞인 출처 | 휠체어→자전거 오인 97회 | 출처 867장 제외 → 0회 |
| 자전거 사진만 대량 추가 (5차) | 휠체어 오인 증가 | 클래스 균형, 섞인 출처 제거 |
| 사진 점수(mAP)로 모델 비교 | 120 epoch(0.861)를 실패로 판단 | **59개 영상 판정으로 비교 → 98.3%로 최고** |
| 한 프레임만 보고 알림 | 오알림 30회 | 프레임 투표 + 확신도 기준 → 1회 |

## 한계와 다음 단계

- **설치 각도:** 테스트 영상은 사람 눈높이 정면 영상이다. 실제 개찰구 앞 2~2.5 m 높이 CCTV 각도로는 평가하지 못했다 → 설치 위치에서 촬영해 추가 학습·평가가 필요하다.
- **구분하지 못하는 것:** 접이식 자전거(늘 허용)와 펼친 자전거, 전동·일반 스케이트보드(그래서 늘 "확인 필요").
- **약한 클래스:** 밸런스보드 탐지율 42%, 어깨에 걸친 보드 같은 드문 자세.
- **전기자전거 분류:** 일반 자전거를 전기로 보는 경우가 8% 남아, 애매한 구간은 역무원 확인으로 넘긴다.
- **측정하지 못한 것:** 최종 모델의 보드 FPS, FP32·INT8 mAP 수치 비교, 실제 알림 전송 지연.
- **다음 단계:** YOLO11s(.dxnn 변환 완료)의 NPU 속도가 30 FPS 이상이면 교체해 작은 물체 탐지율을 올리고, 노선별 예외(예: 7호선 평일 10~16시)를 `config.json` 규칙으로 넣는다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `pm9_async.py` | 실행 프로그램. DEEPX `dx_app` Async 파이프라인 + 판정·투표·알림 (`PMFactory`, `PMVisualizer`, `VoteTracker`, `BikeCalendar`, `EbikeClassifier`) |
| `alert.py`, `alert.env.example` | 텔레그램/디스코드 알림 (비밀값은 `alert.env`에만, 저장소 제외) |
| `config.json` | 확신도·NMS 기준, 자전거 규칙, 임시공휴일, 투표(N/M)·가장자리·알림 대기 시간 |
| `eval_videos.py` | 영상으로 시스템 전체(판정·투표·알림까지) 평가. `--conf --N --M`으로 조건 비교 |
| `eval_map.py` | 같은 검증 사진으로 ONNX(FP32) vs .dxnn(INT8) mAP 비교 |
| `models/` | 최종 모델 `pm9_v7_e120` (.pt / .onnx / .dxnn), 전기자전거 분류기 `ebike_cls.onnx` |
| `compile/pm9.json` | DX-Compiler INT8 변환 설정 |
| `tools/` | 자동 박스 도구(`autolabel.py`), 이미지 수집 보조 스크립트(`naver_image_dl.py`) |
| `results/` | 59개 영상 평가 json, 투표 비교 json, 학습 곡선·혼동 행렬 |
| `data/` | 예시만: 학습 사진 4장(COCO·Open Images), 보정 사진 5장, 테스트 영상 2개(4초), 59개 테스트 영상 목록, 데이터 정리 기록 |
| `docs/` | [작업 기록](docs/WORKLOG.md), [최종 발표자료](docs/final_presentation.pptx), 그림 |

## 실행

라즈베리파이 5 + DX-M1, DEEPX 런타임(`dx-all-suite`) 설치 기준.

```bash
source ~/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate
pip install onnxruntime holidays
sudo timedatectl set-timezone Asia/Seoul     # 요일·공휴일 판단 기준

python3 pm9_async.py --model models/pm9_v7_e120.dxnn --video data/sample_videos/kickboard_12124754.mp4
python3 pm9_async.py --model models/pm9_v7_e120.dxnn --camera 0                 # USB 카메라
python3 pm9_async.py --model models/pm9_v7_e120.dxnn --rtsp rtsp://<주소>       # CCTV
python3 pm9_async.py --model models/pm9_v7_e120.dxnn --video x.mp4 --day weekend   # 시연용 주말 강제
python3 pm9_async.py --model models/pm9_v7_e120.dxnn --video x.mp4 --no-display    # 화면 없이 속도만
```

`dx_app` 위치가 기본값과 다르면 `export DX_APP_PY=<dx_app>/src/python_example`.
알림을 쓰려면 `cp alert.env.example alert.env` 후 값을 채운다.

**평가 재현 (노트북, GPU):** `data/test_videos_59.tsv`의 Pexels 영상을 `<이름>.mp4`로 받은 뒤

```bash
python3 eval_videos.py --model models/pm9_v7_e120.pt --videos <영상 폴더> --out results/eval/eval59.json
python3 eval_videos.py --model <모델> --videos <영상 폴더> --conf 0.25 --N 1 --M 1   # 투표 없음
```

**학습·변환:**

```bash
yolo detect train model=yolo11n.pt data=data.yaml epochs=120 imgsz=640 batch=16 patience=30
yolo classify train model=yolo11n-cls.pt data=<일반/전기 폴더> epochs=60 imgsz=224
yolo export model=best.pt format=onnx imgsz=640 opset=12 simplify=True dynamic=False
dxcom -m pm9.onnx -c compile/pm9.json -o output     # calibration_images/ 에 보정 사진 100장 필요
```

## 데이터와 라이선스

- 학습 데이터 전체는 저작권·용량 때문에 올리지 않았다. 공개 데이터(COCO, Open Images, Roboflow)와 직접 모은 실사 사진으로 만들었고, `data/sample_images`에는 COCO·Open Images 출처 사진만 예시로 넣었다.
- 테스트 영상은 [Pexels](https://www.pexels.com/license/) 무료 영상이며, `data/sample_videos`에는 4초로 자른 2개만 넣었다.
- 처음 커밋 몇 개는 개발 당시 남긴 백업본(`pm9_async.py`의 단계별 사본)으로 개발 순서를 복원한 것이다.
