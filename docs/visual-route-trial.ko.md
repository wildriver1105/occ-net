# 시애틀행 페리에서 촬영한 영상의 통로 표시 시험

[촬영 원본](https://commons.wikimedia.org/wiki/File:Ferry_from_Bainbridge_Island_to_Seattle_-_20180805123748.webm)은 Sikander Iqbal이 2018년 8월 5일 촬영한 *Ferry from Bainbridge Island to Seattle - 20180805123748*이다. 원본 및 축소·무음 변환과 AI 표시를 적용한 영상에는 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)을 적용한다.

## 재시험 영상 보기

[플랫폼의 AI 항로 테스트](http://127.0.0.1:8787/#route-test)에서 **페리 우회**를 선택하고 **AI 표시 켬**을 누르면 같은 시점의 원본 화면과 분석 표시를 비교할 수 있다. **카메라 전환 시연**은 합성 선박의 두 카메라와 계획선을 보여 준다. **목적지 추적**은 [실제 전방 영상과 GNSS 시험](destination-trial.ko.md)이다. 로컬 영상과 기록은 `out/route-suite/`에 있다. 이전 수동 시험은 `out/visual-trial/`에 보존했다.

```sh
.venv/bin/occnet bev --visual-trial out/route-suite --rail-model out/upernet-convnext-tiny
```

### 실제 페리의 측면 영상

분홍색 띠는 카메라에서 물로 보이는 영역을 연결한 후보이다. 촬영 당시 GPS, 자세, 설치각, 계획 항로를 확보하지 못해 선체의 진행 방향과 실제 거리, 좌우현을 알 수 없다. 측면 영상에 시연 지도의 계획선을 덧씌우지 않는다. 화면 오른쪽으로 휜 곡선은 우현으로 조타하라는 의미가 없다.

| 원본 시각 | 프레임 수 | 결과 |
|---|---:|---|
| 0~0.167초 전 | 4 | 후보 연속성 확인 |
| 0.167~1.133초 전 | 29 | 중앙 요트를 피해 화면 오른쪽으로 휘는 우회 후보 |
| 1.133~10.300초 전 | 275 | 중앙 통로가 열려 점차 복귀 |
| 10.300초 이후 | 3 | 카메라가 움직여 여유 영역을 확보하지 못한 1장과 재확인 2장 |

원본의 서로 다른 311프레임을 모두 사용했다. 첫 장이 두 프레임 동안 표시되는 원본 시각을 유지해 `review.mp4`와 무음 비교본 `source.mp4`는 각각 30fps, 312프레임, 10.4초이다. `report.json`에 원본 해시와 집계, `frames.jsonl`에 원본 시각과 검출점, 제외 후 남은 점, 중심선과 띠의 꼭짓점, 보류 이유가 있다.

- 이전 시험은 수동으로 지정한 영역 밖의 부표 검출 1,411건을 전부 무시했다. 재시험은 같은 시각과 검출점으로 시작해 선체 추정 1,355건을 제외하고 56건을 유지했다. 검출 수에는 같은 물체의 반복 관측이 포함된다. 사람이 매긴 정답이 없어 제외 정확도를 산출하지 않았다. 오른쪽 고정물과 난간 일부에 주황색 선박 오인이 남는다.
- UPerNet의 난간·펜스 분할에서 하단 또는 측면에 이어지는 큰 구조를 찾고, 지지대 사이의 긴 선을 에지와 허프 변환으로 보완한다. 현재 프레임에 근거가 있고 최근 네 장 중 세 장 이상에서 일치하면 파란색으로 표시하고 해당 부표 접점을 제외한다. 선박 점수가 높은 픽셀은 유지한다. 확정 전의 가림도 수면 후보에서 제외한다. 독립된 얇은 줄, 다른 배의 난간, 접안 중인 부두와의 구별에는 추가 검증이 필요하다.
- 분석 좌표는 640×360이다. 수면 점수 220/255 이상을 사용하고, 선박 점수 48/255 이상인 곳과 부표·밀집 영역 주위 15픽셀을 차단한다. 수면 상단과 난간 위치에서 탐색 깊이를 정하고 좌우 곡선들을 비교한다. 중앙이 막히면 시작점도 보이는 수면으로 옮길 수 있다. 선체에서 시작점까지 이어지는 항행 가능성은 확인하지 않는다.
- 5프레임 연속 확인, 최근 최대 7장의 중앙값, 1픽셀 이내 변화 무시와 축별 최대 2픽셀 이동 제한을 적용한다. 중심선은 2차 곡선으로 맞추고 경계는 소수점 좌표로 그린 뒤 4배 해상도에서 축소한다. 최종 띠 전체와 4픽셀 여유 영역을 현재 프레임에서 재검사하고 실패하면 즉시 지운다. 표시한 304장에 걸쳐 연속 중심선의 최대 이동은 축별 2픽셀이었다. 이전에 중앙 고정으로 255장만 표시한 결과와 탐색 방식이 달라 정확도가 향상됐다고 단정할 수 없다.

### 카메라 선택 합성 시험

`camera-choice.mp4`는 별도 합성 시험이다. 고정된 계획 항로와 두 카메라를 두고 선체가 좌현으로 85° 돌면서 롤이 변하는 상황을 만들었다. 15fps, 총 135장 중 0부터 세어 55번(약 3.67초)에 선수에서 우현으로 한 번 전환했다. `camera-choice.json`에 각 화면의 점수와 선택 이력을 남겼다. 설치 위치와 방위는 [선박 설정과 항로 투영](bev.ko.md)에 따라 입력한다. 두 시험 모두 관측·검증 전용이며 조타 명령을 만들지 않는다.

## 다시 분석하기

FFmpeg와 Apple SD Gothic Neo 글꼴이 있는 Mac에서 사용한다. 기존 로컬 가중치 `out/upernet-convnext-tiny`와 `src/occnet/farms/buoy-v12.safetensors`가 필요하다. 페리 영상 렌더러는 출처, 프레임 시각과 비교 대상 일치를 위해 원본 해시를 확인한다. 새 결과는 다른 출력 폴더에 둔다.

```sh
mkdir -p out/visual-repeat
curl -fL https://upload.wikimedia.org/wikipedia/commons/1/17/Ferry_from_Bainbridge_Island_to_Seattle_-_20180805123748.webm -o out/visual-repeat/seattle.webm
.venv/bin/python scripts/visual_route_trial.py out/visual-repeat/seattle.webm --out out/visual-repeat
.venv/bin/python scripts/camera_choice_trial.py --out out/visual-repeat
.venv/bin/occnet bev --visual-trial out/visual-repeat
```
