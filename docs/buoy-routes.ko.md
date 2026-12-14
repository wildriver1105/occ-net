# 부표 영상에서 만든 항로 후보 학습 세트

원본은 sailing-detection의 [Buoy 5TH VERSION v12](https://app.roboflow.com/sailing-detection/buoy-5th-version/12)이며 원본 표기는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이다. 사진은 그대로 복사했다. 원본 주석을 다각형으로 변환하고 [OpenMMLab UPerNet ConvNeXt Tiny](https://huggingface.co/openmmlab/upernet-convnext-tiny)로 추정한 지형, 수면과 영상 내 통로를 추가했다.

**자동 생성한 약한 라벨이다.** 목표 지점, 카메라 방향, 수심, 암초, 어망, 통항 제한과 상대선의 미래 위치를 알 수 없다. 드론과 선상 사진도 섞여 있다. 중심선을 조타 명령이나 실제 항적으로 쓰지 않는다. 실선 적용 전에는 해도, 자세, 위치와 시간 정보를 대조하고 사람이 검증한 별도 시험 세트가 필요하다.

## 학습 파일

프로젝트 루트에서 다음 명령으로 YOLO 분할 학습을 시작할 수 있다. 작은 부표가 많으므로 해상도와 배치 크기는 장치에 맞춘다. 폴더를 옮겼다면 data.yaml의 path를 새 절대 경로로 바꾼다.

```sh
uv run --extra sail-yolo yolo segment train model=yolo11n-seg.pt data="$PWD/data/buoy_routes/data.yaml" imgsz=960 batch=2 epochs=50
```

- `data.yaml`은 train.txt, val.txt, test.txt에 명시한 사진만 사용한다. 같은 영상에서 나온 프레임은 한 분할에만 배치했다. 파일명 기준이라 서로 다른 영상의 같은 장소까지 분리하지는 못한다. 기존 분할은 manifest.jsonl의 source에서 확인한다.
- `labels/<split>/*.txt`는 YOLO 분할 형식이다. 원본 박스는 네 꼭짓점으로 바꿨다. 0 부표, 1 양식장, 2 부유물, 3 다른 선박, 4 해안·섬·육상 구조물, 5 자선 부품, 6 항로 후보 띠다. 박스에서 바꾼 영역은 실제 윤곽보다 넓을 수 있다. 4는 기존 다각형과 지형 추정치를 합치고 원본 해안 박스 안의 하늘·수면을 걸러 다시 추출했다. 작은 섬이나 먼 해안이 누락될 수 있다.
- `masks/<split>/*.png`는 별도 수면 분할용 단일 채널 정수 마스크다. **YOLO 번호와 다르다.** 0 하늘, 1 가시 수면, 2 해안·섬, 3 외부 물체, 4 자선 부품, 255 불확실이다. 가로 640픽셀이며 원본 비율에 맞췄다. 최근접 보간으로 크기를 맞추고 손실에서 255를 제외한다. 자선 부품은 카메라 시야를 가리는 영역으로 처리한다. 이 마스크에도 위 분할 목록을 사용한다.
- `review.html`을 브라우저에서 열면 자선 부품과 다른 라벨이 겹친 원본 사진을 볼 수 있다. 라벨 숨기기로 원본과 비교한다.
- `review.tsv`에는 원본 외부 물체·해안 라벨 면적의 절반 넘게 자선 부품 영역과 겹치는 사진을 기록했다. 검수 전까지 세 분할 목록에서 제외했다. 일부만 겹치거나 라벨이 누락된 사례까지 찾는 검사는 아니다.
- `manifest.jsonl`의 centerline은 사진 좌상단을 원점으로 가로·세로를 각각 0~1로 정규화한 두 점이다. 아래쪽에서 먼 쪽 순서다. 값이 null이면 선 학습에서 제외한다. `summary.json`은 검수 보류까지 포함한 집계다.

## 후보 기준과 검수

가시 수면 확률이 220/255 이상이고 외부 물체, 해안선 원본 영역 및 자선 부품과 겹치지 않는 곳에서만 찾는다. 사진 하단 중앙 부근에서 여러 방향으로 폭이 좁아지는 직선 띠를 비교한다. 충분히 길고 가장자리까지 여유가 있는 띠를 선호한다. 양식장 라벨이 있거나 부표가 15개 이상이면 보류한다. 이 수치들은 사진 선별용 가정이며 물리적 안전거리와 관계없다.

기본 YOLO 학습에서는 보류 장면도 외부 물체와 자선 부품 학습에 쓰고 6번 후보가 없는 예로 취급한다. 보류가 곧 통항 불가를 뜻하지는 않는다. 정답 항로 학습이나 실해역 성능 평가에는 선장 검토가 필요하다. 원본과 예측을 대조할 때 반사광, 얇은 라이프라인, 항구, 양식장 줄, 수평선의 작은 섬을 우선 확인한다.

## 재생성

기존 결과를 덮어쓰지 않으므로 새 출력 폴더를 지정한다. 아래 첫 명령은 모델을 한 번 내려받는다. 영상 분석과 변환은 로컬에서 실행한다.

```sh
uv run hf download openmmlab/upernet-convnext-tiny config.json preprocessor_config.json model.safetensors --revision 876ffc56b819a829448f7e81e9f8606deef6fb65 --local-dir out/upernet-convnext-tiny
uv run python scripts/buoy_segment.py
uv run python scripts/buoy_routes.py --output data/buoy_routes_v2
```

다음 명령은 모든 라벨의 좌표, 자선 마스크 일치, 항로 후보와 가시 수면의 일치, 분할 중복을 검사하고 YOLO 분할 로더에서 배치를 읽는다.

```sh
uv run --extra sail-yolo python scripts/check_buoy_routes.py data/buoy_routes_v2 --yolo
```
