# 해도 기준점으로 선박 위치와 카메라 거리 보정하기

등대나 방파제 끝의 사진을 해도 좌표에 한 번 연결하면 이후 영상에서는 자동으로 찾는다. 선박의 수평 위치 보정량과 카메라의 수평 거리 배율을 함께 추정한다. [항로 재생](route-replay.ko.md)과 [실시간 어장 지도](farm-map.ko.md)에 적용된다. 어장 부표가 보이지 않아도 작동한다.

**실선 시험용 관측 기능이다.** 해도와 원본 센서 로그는 그대로 유지한다. 자동 조타, 윈치, 플로터에 값을 송신하지 않는다. 같은 해도에 공통 위치 오차가 있으면 서로 잘 맞는 관측으로도 그 오차를 알아낼 수 없다. 실제 정확도는 독립 측량값으로 확인한다.

## 1. 시험 해역의 기준점 등록

해도에서 사용할 구조물만 WGS84 경도·위도 순서의 GeoJSON으로 추출한다. S-57 원본은 [GDAL의 S-57 읽기 기능](https://gdal.org/en/stable/drivers/vector/s57.html) 등으로 필요한 레이어를 먼저 변환한다. 이 명령의 입력은 검토한 GeoJSON이다. 아래 좌표와 높이는 형식 설명을 위한 가상 값이다.

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {"type": "Point", "coordinates": [129.001, 35.001]},
      "properties": {
        "id": "L1", "kind": "lighthouse", "height_m": 11.2,
        "accuracy_m": 0.5, "verified": true
      }
    },
    {
      "type": "Feature",
      "geometry": {"type": "LineString", "coordinates": [[129,35], [129.0005,35.001]]},
      "properties": {
        "id": "B1", "kind": "breakwater_end", "end": "last",
        "height_m": 0, "accuracy_m": 0.8, "verified": true
      }
    }
  ]
}
```

- 등대는 점, 방파제는 점 또는 선으로 지정한다. 선에서는 확인한 끝을 `first` 또는 `last`로 지정한다. 방파제의 육지 쪽 끝을 자동 선택하지 않는다.
- `verified`는 실제 구조물, 좌표, 사진에서 찍을 지점, 기준 높이를 대조한 뒤에만 켠다. 구조물마다 고유 ID를 쓴다. 같은 구조물의 여러 모습은 같은 ID로 묶는다. `accuracy_m`은 수평 위치 불확실성의 추정치로 0 초과 5m 이하를 받는다. 근거가 없으면 대상에서 뺀다.
- `height_m`은 영상에 찍히는 **그 지점의 촬영 당시 수면 위 높이**다. 등실 중심을 쓰려면 그 중심의 수평 좌표와 수면 기준 높이를 확인한다. 높이 기준과 조위를 확인하지 않은 해도 등고를 그대로 쓰지 않는다. 0은 해당 좌표에 있는 수면 접점이 실제 보이는 경우에 쓴다. 경사진 사석 끝이나 파도가 끊기는 위치는 기준점으로 부적합하다.
- 현재 높이는 한 실행에서 고정된다. 조위가 달라지면 높이를 다시 산정해 구간을 나눈다. 카메라·해도·사진이 바뀌면 별도 프로필 경로를 사용한다.

예시에서 `data/calib/site.geojson`은 위 형식으로 준비한 파일이다. 기준 영상에서 지점을 클릭한 뒤 Enter로 저장한다. 사진은 어장·항로 시험과 별도 항차에서 얻는 편이 좋다.

```sh
.venv/bin/occnet route pick reference.mp4 --frame 32 --name L1 -o data/calib/points.csv
.venv/bin/occnet route pick reference.mp4 --frame 95 --name L1 -o data/calib/points.csv
.venv/bin/occnet route pick reference.mp4 --frame 95 --name B1 -o data/calib/points.csv
.venv/bin/occnet route references reference.mp4 --chart data/calib/site.geojson \
  --clicks data/calib/points.csv --radius 25 -o data/calib/site-views
```

`references`는 각 클릭 주위를 잘라 PNG로 저장하고 좌표와 연결한 `landmarks.geojson`을 만든다. 등록 전에 모든 ID에 대해 한 번 이상 클릭한다. 이미 사진이 있다면 각 항목의 properties에 `"templates": [{"image":"L1.jpg","box":[518,100,31,39],"anchor":[533,130]}]` 형태로 직접 추가해도 된다. 이미지 경로는 GeoJSON 폴더 아래에 둔다. box는 원본 사진에서 왼쪽 위 x, y, 폭, 높이 순서이며 anchor는 원본 사진에서의 기준점 픽셀이다. 각도·거리·광량별 사진을 추가하되 움직이는 배와 물결이 사진 대부분을 차지하지 않게 한다.

## 2. 카메라와 SeaTalk 연결

[시간, 렌즈와 설치각](route-replay.ko.md)을 먼저 맞춘다. [어장 반복 통과 보정](farm-calibration.ko.md)에서 검증한 카메라 YAML도 사용할 수 있다. 두 방식이 같은 거리 배율을 동시에 학습하지 않도록 `--profile`과 `--landmarks`는 함께 쓰지 않는다. 기준점 보정을 적용한 결과는 어장 보정 훈련에 재사용하지 않는다.

```sh
.venv/bin/occnet farms map --host 192.168.1.50 --port 11050 \
  --camera-index 0 --camera bow --config data/calib/bow-route.yaml \
  --landmarks data/calib/site-views/landmarks.geojson \
  --landmark-profile data/calib/bow-site.json --save-video -o out/site-01
```

실제 게이트웨이 주소와 카메라 번호를 사용한다. Q로 종료한다. 녹화 영상에는 `--host`와 `--port` 자리에 `--video`, `--log`와 시각 동기화 인자를 넣는다. `--landmark-profile`을 생략하면 이번 실행에서만 보정한다. 동일 프로필은 한 번에 한 실행에서 사용한다.

노란 십자가가 카메라에서 찾은 점, 자홍색 원이 보정 후 해도 투영점이다. 숫자는 기준점의 수평 불일치 거리다. 하단에 확인된 점 수, 선박 위치에 더한 북·동 방향 거리(m), 배율을 표시한다. `farms.geojson`의 `vessel`은 표시용 위치이며 `raw_vessel`과 `landmarks`에서 원본 위치와 보정량을 함께 확인한다. 이미 누적한 어장 관측은 소급 이동시키지 않는다.

## 3. 보정 채택 조건

1. 원본 위치와 자세, 카메라 설치값으로 기준점을 영상에 투영해 검색 영역을 정한다. 색상 사진을 0.55~1.7배로 바꿔가며 정규화 상관값을 계산한다. 점수 0.80 미만, 다른 후보와 차이 0.06 미만, 두 ID가 10px 이내에 겹치는 경우를 제외한다. 점수는 확률이 아니다. 연속 세 프레임에서 위치가 일관된 점만 사용한다.
2. 렌즈 왜곡을 제거한 시선과 기준점 높이 평면의 교점으로 수평 벡터를 구한다. GNSS 안테나에서 카메라까지의 오프셋은 별도로 계산한다. 1px 변화로 거리가 3m 넘게 바뀌거나, 뒤쪽 교점, 수평선 부근, 범위 밖, 과도한 좌표 불일치는 제외한다.
3. 각 점에서 `해도 좌표 − 원본 카메라 위치 ≈ 북·동 위치 보정량 + 거리 배율 × 관측 벡터`를 만족시키도록 구한다. 좌표 불확실성과 픽셀 민감도로 가중하고 큰 잔차의 영향을 줄인다. 설치각은 이 과정에서 고정한다. GPS·자세·동기화 오차가 섞일 수 있어 추정한 이동량 전체가 GPS 고장이라는 뜻은 아니다.
4. 서로 다른 두 기준점 이상, 충분한 방향 분리, 3m 이상 이동이 필요하다. 한 개만 보이면 측정만 기록한다. 약 6초씩 구간을 나누고 마지막 2초를 검증용으로 남긴다. 검증 구간의 중앙 오차가 줄고 95백분위와 거리 오차, 각 기준점의 오차가 허용 범위에 들어야 다음 프레임부터 적용한다. 한 번에 이동량 최대 1m, 배율 변화 최대 0.02로 제한한다. 누적 위치 보정은 최대 8m, 초기 배율과 차이는 최대 0.12다.
5. 센서 무효, 프레임 간격 1.5초 초과, 복수 기준점 관측 중단 2초 초과, 채택 또는 안정 확인 후 10초 초과 시 임시 보정을 해제한다. 겹치지 않는 연속 두 구간에서 추정 배율 차이가 0.02 미만이고 검증을 통과하면 적용 배율을 보존한다. 위치 이동량은 다음 항차에 넘기지 않는다. 프로필은 카메라 ID, 해상도·렌즈, 장착 설정, 해도와 사진 해시가 일치해야 읽는다.

위 수치는 시험용 초기 설정이다. 미등록 구조물, 가림, 큰 시점 변화, 야간, 먼 거리와 큰 파도에 대한 성능은 별도 검증이 필요하다. 물체가 보이지 않을 때 항법 정보를 독립 복원하지 않는다.

## 4. 재현과 독립 검증

```sh
d=out/landmark-test
.venv/bin/python scripts/landmark_demo.py "$d"
.venv/bin/occnet route replay "$d/input.mp4" --config "$d/camera.yaml" \
  --log "$d/sensor.csv" --route "$d/plan.csv" --landmarks "$d/chart.geojson" \
  --landmark-profile "$d/profile.json" -o "$d/run"
.venv/bin/python scripts/check_landmarks.py "$d/run" "$d/truth.csv"
.venv/bin/python scripts/check_landmarks.py "$d/run" "$d/truth.csv" --first 80
```

- `overlay.mp4`와 `frames.csv`에서 보정한 선박 위치와 계획 항로를 확인한다. `landmarks.jsonl`에 프레임별 원본과 적용 위치, 적용한 [북 m, 동 m, 배율], 관측 픽셀·좌표, 해도 좌표, 오차와 채택 사유가 남는다. `landmark-report.json`은 관측·구간별 집계다. 기존 `residuals.csv`는 수동 입력한 별도 검증점 전용이다.
- 실선 평가에는 **보정 입력과 독립적인** RTK 등 기준 위치를 노출 시각과 안테나 위치에 맞춘다. CSV 헤더는 예를 들어 `frame,lat,lon,L1,B1`이다. frame은 원본의 0번부터 시작한다. 선택 항목인 ID별 값은 해당 프레임 카메라부터 기준점까지 독립적으로 확인한 수평 거리(m)다. 누락한 값은 빈칸으로 둔다. 이 CSV는 사후 평가에만 쓴다.
- 합성 시험은 4fps, 32초, 129프레임이다. 입력에 북쪽 1.8m, 서쪽 1.4m 편차와 잡음을 추가했고 정답 배율은 1.06이다. 전체 구간과 20초 이후를 별도로 평가한다. 합성 장면은 등록한 형상을 재사용하므로 실제 인식률과 실해역 정확도는 따로 측정해야 한다.
