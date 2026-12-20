# 녹화 영상에 계획 항로를 표시하고 오차 측정하기

`occnet route`는 실선 시험의 **사후 분석 도구**다. 영상 프레임마다 선박 위치와 자세를 복원해 계획선을 그린다. 파란 선은 사용자가 제공한 계획 경로다. 이 버전은 수심·장애물·가림을 판정하지 않으므로 섬이나 펜스 위에도 선이 보일 수 있다. 조타와 윈치에 명령을 보내지 않는다. 전체 개발 방향은 [영상 항로 표시 설계](route-overlay.ko.md)에 정리했다.

등대·방파제와 해도 좌표를 이용한 [선박 위치·거리 자동 보정](landmarks.ko.md)도 사용할 수 있다.

## 1. 합성 예제로 설치 확인

프로젝트 루트에서 실행한다. 출력은 새 폴더를 사용한다. 프로젝트 가상환경이 없다면 먼저 `uv sync`를 실행한다.

```sh
.venv/bin/python scripts/route_demo.py out/demo-input
.venv/bin/occnet route replay out/demo-input/input.mp4 \
  --log out/demo-input/gateway.jsonl --route out/demo-input/plan.csv \
  --config out/demo-input/camera.yaml --marks out/demo-input/marks.csv \
  --sightings out/demo-input/contacts.csv -o out/demo-result
```

8초 영상의 5m 격자는 수면을 나타낸다. 선박을 첫 구간에서 우현으로 2m 떨어뜨리고 기준점에 가로 3px, 세로 4px 오차를 넣었다. 결과는 계획선 거리 중앙값 2m, 재투영 오차 중앙값 5px이다. 80~95번 프레임에서 자세가 빠져 16프레임은 선이 사라진다. 이 수치는 알고리듬 시험용이며 실제 선박의 정확도는 따로 측정해야 한다.

## 2. 실선 기록 준비

- 카메라를 선체에 고정한다. 해상도와 화각을 유지하고 동적으로 화면을 자르거나 수평을 고정하는 기능은 끈다. 영상·컴퓨터 시계를 맞춘다. 녹화 전후에 동일 시계의 시각 표시를 촬영하는 등 첫 프레임의 실제 시각과 장시간 드리프트를 확인할 근거를 남긴다. 파일 수정 시각을 녹화 시작 시각으로 간주하지 않는다.
- [설정 예시](../configs/route.yaml)를 복사해 실측값을 입력한다. `height_m`은 배가 수평일 때 수면에서 렌즈 중심까지 높이다. `offset_frd_m`은 GNSS 안테나에서 렌즈까지 선수·우현·아래 방향 거리다. 설치각은 도 단위로 우현을 보는 yaw, 위로 드는 pitch, 우현이 내려가는 roll을 양수로 한다.
- `hfov_deg`는 가로 화각만 사용하는 근사 모드로 화면에 EST. LENS가 뜬다. 정밀 시험에는 이 항목을 지우고 `intrinsics`로 동일 촬영 모드의 CameraModel JSON을 지정한다. 경로는 YAML 위치 기준이다. 예를 들어 `occnet calib intrinsics --camera iphone`이 만든 `data/calib/iphone.json`을 쓸 수 있다. 화면비 변경이나 다른 크롭은 재보정한다.
- 아래 예시에서 장비 주소와 파일명은 실제 값으로 바꾼다. 녹화보다 먼저 수신을 시작하고 영상 종료 뒤 Ctrl+C로 중지한다. 연결이 끊기면 기존 파일을 보존하고 새 파일명으로 재시작한다.

```sh
mkdir -p out/trip01
cp configs/route.yaml out/trip01/camera.yaml
.venv/bin/occnet route record 192.168.1.50 --port 11050 -o out/trip01/gateway.jsonl
```

기본 기록기는 TCP로 읽기만 한다. [Axiom 항로 기록](axiom.ko.md)을 위한 `--axiom` 옵션은 이 연결에만 `RAW ON`을 요청한다. position·gnss·heading·attitude·variation에 컴퓨터의 **수신 시각**을 Unix 초로 붙인다. 장치의 노출 시각이나 송신 시각과 차이가 날 수 있다. 동종 센서가 둘 이상이면 YAML의 `sources`에서 메시지 종류별 src를 고른다. 영상과 로그, 계획 항로, 보정 파일을 [동일 항차로 보관](sea-trial-data.ko.md)한다.

## 3. 입력 형식과 동기화

- **계획 항로**는 플로터에서 내보낸 GPX의 단일 `rte` 안에 순서대로 놓인 `rtept` 또는 `lat,lon` 두 열의 CSV다. WGS84 십진도 좌표를 최소 2개 지정한다. 실제 기록 항적 `trk`를 계획선으로 쓰면 이탈 거리가 과소평가된다. 이 버전은 각 구간을 직선으로 근사한다. 구간은 50km 이하, 전체 경유지는 현재 위치에서 100km 이내로 잘라 쓴다. 교차·왕복 구간은 해당 구간만 별도 파일로 준비한다.
- **항법 로그**는 위 기록기의 JSONL 또는 아래 형식의 CSV다. 시간은 같은 기준의 초 또는 시간대를 포함한 ISO 8601이다. 선수방위의 `ref`는 `True` 또는 `Magnetic`이다. 자북이면 동편 양수인 `var_deg`가 필요하다. YAML에 `variation_deg`를 명시하면 로그의 자편각보다 우선한다. 진북에는 적용하지 않는다.
- **시각**은 영상의 첫 프레임을 `--start`로 지정하고 이후 프레임은 영상 PTS 차이를 사용한다. 첫 프레임이 0초인 상대 로그라면 생략한다. 가변 프레임, 카메라 시계 드리프트 또는 잘못된 PTS에는 `--start` 대신 `--frame-times times.csv`를 사용한다. 이 표에는 0부터 끝까지 한 행씩 `frame,timestamp`를 기록한다. `--offset-s 0.12`는 모든 노출 시각에 0.12초를 더해 그만큼 뒤의 센서를 조회한다.
- 각 채널은 양옆의 유효한 샘플 사이만 보간한다. 방위는 359°와 1° 사이에서 0°를 지난다. 위치는 position이 없을 때만 gnss를 사용한다. fix가 기록됐으면 유효 상태와 수명을 확인한다. 기록이 없으면 측위 품질은 미확인이다. `max_gap_s`, `max_rate_dps`, `gps_noise_m + max_speed_mps × 시간차` 등의 한계는 실험용 초기값이다. 센서 주기와 실측 노이즈에 맞춰 조정한다.

```csv
timestamp,lat,lon,heading_deg,ref,roll_deg,pitch_deg,var_deg,fix
2026-12-14T09:00:00.000+09:00,35.000000,129.000000,359,True,2.1,-0.3,,GNSS fix
2026-12-14T09:00:00.200+09:00,35.000003,129.000000,1,True,2.2,-0.1,,GNSS fix
```

## 4. 기준점과 어장 관측점 찍기

위치를 별도로 측량한 고정 표지를 선택한다. 좌표와 높이는 반드시 영상에서 클릭하는 지점과 일치시킨다. 예를 들어 등대의 수면 접점은 높이 0m, 등화는 당시 수면 기준 높이를 입력한다. 아래 좌표는 명령 형식 예시다. 지정한 원본 프레임에서 클릭하고 Enter를 누르면 CSV에 추가된다. Esc는 취소다.

```sh
cd out/trip01
../../.venv/bin/occnet route pick bow.mp4 --frame 120 --name pier-A \
  --lat 35.0005 --lon 129.0001 --height-m 0 -o marks.csv
../../.venv/bin/occnet route pick bow.mp4 --frame 140 --name float-01 -o contacts.csv
../../.venv/bin/occnet route replay bow.mp4 --log gateway.jsonl --route plan.gpx \
  --start '2026-12-14T09:00:00.000+09:00' --config camera.yaml \
  --marks marks.csv --sightings contacts.csv -o pass01
```

두 CSV는 선택 사항이다. 기준점이 없으면 픽셀 오차는 `null`이다. 창을 사용할 수 없는 환경에서는 아래 헤더로 직접 입력할 수 있다. 프레임과 픽셀은 0부터 시작한다. 원본 영상 왼쪽 위가 원점이고 u는 오른쪽, v는 아래로 증가한다.

| 옵션 | CSV 열 | 의미 |
|---|---|---|
| `--marks` | `frame,id,u,v,lat,lon,height_m` | 위치를 아는 기준점. 노란 십자가가 관측점, 분홍 원이 예측점 |
| `--sightings` | `frame,id,u,v` | 미확인 물체의 **수면 접점**. 부표 꼭대기나 박스 중심은 쓰지 않는다 |

## 5. 결과 판독

| 파일 | 확인할 내용 |
|---|---|
| `overlay.mp4` | 무음 검토용 영상. 입력 프레임 순서를 유지하고 출력 FPS는 고정된다. 정확한 계측에는 CSV의 시각을 쓴다. |
| `frames.csv` | 프레임 시각, 자세, 상태, 가장 가까운 계획 구간 번호(1부터), 이탈량과 거리 |
| `residuals.csv` | 기준점별 관측·예측 좌표, 예측에서 관측을 뺀 가로·세로 오차, 유클리드 거리(px). 측정에서 제외한 이유도 기록한다. |
| `summary.json` | 유효 표본 수, 중앙값, 95백분위, RMS, 최댓값, 표시 비율, 중단 사유와 사용한 설정 |
| `observations.geojson` | 미확인 수면 접점의 경도·위도, 시각, 프레임, ID, 거리 추정치 |

`xte_m`은 가장 가까운 계획 구간의 연장선 기준 횡이탈량으로 우현이 양수다. `distance_m`은 끝점을 포함한 유한 경로까지의 최단 거리다. 둘 다 GNSS 안테나 기준이다. 경유지를 지나 직진하는 경우 횡이탈량이 0이어도 경로까지의 거리는 커질 수 있다. 이 값들은 GPS 자체의 정확도를 나타내지 않는다.

`reprojection_px`는 독립 기준점에 대한 정렬 오차이다. 설치각, 위치, 자세, 시각, 표지 좌표의 오차가 모두 포함된다. 직진 중 일정한 편향과 선회 중에만 생기는 편향을 구분한다. 같은 원본으로 시간 오프셋을 달리해 비교할 때는 각 실행에서 공통으로 측정된 기준점을 비교하고, 개선 여부는 별도 항차에서 확인한다. `out_of_view`는 선이 화면 밖이거나 거리 제한 밖인 경우다. `gap_*`, `jump_*`, `no_fix`, `missing_variation` 등은 항법 자료에 문제가 있어 투영을 중지한 경우다.

### 해도에 없는 어장

카메라에서 자동으로 부표군을 찾고 여러 위치에서 본 경계를 합치려면 [양식장 관측 지도](farm-map.ko.md)의 `occnet farms map`을 사용한다. 아래 설명은 `occnet route replay`에서 수동으로 찍은 점에 적용된다.

접점에서 카메라 광선을 수면 평면과 교차시켜 위치를 추정한다. 수평선 위, 거리 제한 밖, 자세 결측 등은 제외된다. 수평선에 가까운 점은 작은 피치 오차에도 추정 거리가 크게 바뀐다. 파일의 각 점은 `unverified` 상태로 유지한다. 가까운 관측점 여러 개를 어장 외곽선으로 자동 확정하지 않는다. 별도 검수 후 선박의 관측 레이어에서 사용한다. 공식 전자해도는 [IHO의 ENC 설명](https://iho.int/uploads/user/Services%20and%20Standards/ENCWG/ENCWG8/ENCWG8-4.5_2023_EN_IHO%20S-67%20Mariners%20Guide%20to%20use%20of%20ENC%20data%20in%20ECDIS.pdf#page=18)에 따라 공식 업데이트와 구분한다.

좌표 변환은 [지구 중심 좌표에서 국소 좌표로의 변환](https://proj.org/en/stable/operations/conversions/topocentric.html)을 사용해 북·동 거리를 구한다. 근거리 수면은 평면으로 근사하고 선체 회전과 카메라 설치 회전을 차례로 반영한다. 렌즈 보정은 [OpenCV 일반 투영](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)과 [어안 투영](https://docs.opencv.org/4.5.5/d2/d14/namespacecv_1_1fisheye.html)을 구분한다.
