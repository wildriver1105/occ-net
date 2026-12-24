# OCC-Net 항해 재생 실험

영상과 관측 기록을 같은 시각에 재생하는 사후 분석 도구다. 선박 장비에 명령을 보내지 않는다. 항적을 재사용한 시험선은 나중에 수집된 위치도 포함하므로 독립적인 자율항해 검증에는 사용할 수 없다.

## 다른 컴퓨터에서 재생하기

OCC-Net-Replay.zip을 빈 폴더에 풀고 원본 MP4들을 이름 그대로 한 폴더에 둔다. Python 3.11 이상과 원본 영상 코덱을 지원하는 브라우저를 사용한다. 압축을 푼 폴더에서 다음을 실행한다.

```sh
python3 run_replay.py "/path/to/original-videos"
```

실행기는 번들과 영상의 SHA-256을 확인한 뒤 이 컴퓨터에서만 http://127.0.0.1:8792/ 를 연다. 영상은 별도이고 GPS·AIS 등 위치 자료는 번들에 들어 있으므로 비공개로 보관한다. 오프라인 지도는 해안선과 관측 해도 레이어 중심으로 간소화했다. 기본 재생은 원본 30프레임마다 저장된 모델의 검출 상자와 PTS를 사용한다. 프레임별 센서 결합, 거리, 간섭, 우회 후보와 화면 투영은 다시 계산한다. 새 모델 추론은 오프라인 번들에서 비활성화된다.

Node.js 24로 동일 입력의 계산 결과를 비교할 수 있다. 새 파일 이름을 쓴다.

```sh
node --test overlay.test.cjs
node report.cjs data check.csv
node report.cjs data raw.csv --raw
```

기본 보정값으로 생성한 check.csv를 Fusion.csv와 비교한다. 추론 시간은 저장된 값이다. 한 프레임에서 여러 물체를 검출하면 CSV에 여러 행이 생긴다. 표본 수는 영상 번호와 프레임 번호의 조합으로 센다. 브라우저에서 수정한 설정이나 직접 불러온 계획 GPX는 CLI에 반영되지 않는다.

## 원시 자료에서 다시 분석하기

저장소의 scripts/voyage/replay에서 실행한다. SOURCE는 obs-*.zip 한 개, 원본 MP4들과 시간순 GPX 항적 하나 또는 두 개가 있는 폴더다. DATA와 OUTPUT은 새 경로를 사용한다. GPS 송신원이 여럿이면 prepare.py에 --gps-source와 장치 주소를 지정한다. 해안 추출은 이 Mac의 nav 서비스 127.0.0.1:8001 또는 기존 DATA/tiles 캐시를 사용한다.

```sh
python3 prepare.py "$SOURCE" "$DATA"
python3 align.py "$DATA"
python3 coast.py "$DATA"
python3 vision.py "$DATA" "$MODEL"
python3 export.py "$DATA" "$OUTPUT"
node report.cjs "$DATA" "$OUTPUT/Fusion.csv" "$OUTPUT/Return-fusion-only.gpx"
node report.cjs "$DATA" "$OUTPUT/Fusion-raw.csv" --raw
python3 portable.py "$DATA" "$OUTPUT/OCC-Net-Replay.zip"
```

- 전처리 검증 환경은 Python 3.12, FFmpeg·ffprobe 8.1.1, NumPy 2.5.1, OpenCV 5.0.0이다. 번들 생성에는 DATA 상위 폴더의 maplibre-gl.js와 maplibre-gl.css가 필요하다.
- 영상 추론은 별도 환경의 torch 2.13.0, ultralytics 8.4.110, numpy 2.4.6, opencv-python 5.0.0.93으로 수행했다. MODEL은 별도 보관하는 Resonance 11s 가중치 파일이다. 사용한 파일의 SHA-256은 10d41c6ef089271e626c0c4a02a108058369138ef6cc0d5f387ea024d4963b45 이다. 가중치와 영상은 Git 및 번들에서 제외한다. CPU·MPS, 영상 디코더와 전처리의 차이로 재추론 결과가 달라질 수 있다.
- 기존 선박 Mac에서 python3 install.py "$DATA"로 127.0.0.1:8791 재생 서비스를 설치한다. 실시간 재추론은 DATA 상위의 replay-vision/.venv 및 replay-vision/resonance11s.pt를 사용한다. 현재 RayNet은 독립된 실선 모니터에서 본다. 기존 항해 기록 환경에서 python3 ../install.py monitor bev-ui 로 설치하면 127.0.0.1:8793에만 바인딩된다. 영상은 선박 Mac의 viewer-code.txt로 인증하며 녹화 중인 파일을 읽는다.

## 결과 해석

- 원본 creation_time과 PTS를 보관한다. 배경 특징점의 수평 이동과 20초간 선수방위 변화를 대조하여 영상마다 일정한 시계 오차를 추정한다. 회전 정보가 부족하거나 후보가 모호하면 원시 시각을 유지한다. 강한 상관관계와 다른 두 영상의 일치가 있으면 보조 근거로 사용한다. 시계 드리프트와 센서 지연은 별도 실측하지 않았다. DJI-sync.csv에서 원시 시각, 적용한 이동량과 정렬 시각을 비교한다.
- 영상 중간 시각에 가장 가까운 항적 구간을 선택한다. 한 영상 안에서 출항과 복귀가 바뀌는 경우에는 구간 분리가 필요하다. 복귀 GPX가 선박 위치와 25m 넘게 다르거나 비교값이 없으면 같은 시각의 선박 GPS로 대체한다. 이상 구간 전후와 60초 초과 공백 등은 5초 간격으로 보충한다. 별도 GPX의 단일 rte 경로도 브라우저에서 읽을 수 있다.
- Quantum 패킷의 거리와 방위 해석은 [OpenCPN radar_pi](https://github.com/opencpn-radar-pi/radar_pi/blob/master/src/raymarine/RaymarineReceive.cpp)를 참고했다. 수신 시각의 GPS와 선수방위로 반사를 배치하고 반복 관측된 반사군을 추적한다. 넓은 반사군은 정적 경계로 취급한다. 레이더 이동 추정은 최대 15초, AIS 등속 예측은 최대 60초다. 30초를 넘긴 AIS 보고는 제외한다. 일대일 대응이 불명확하면 대상을 별도로 유지한다.
- 기본 카메라 높이 2m, 가로 화각 80°, 상대 방위 0°는 가정값이다. 단안 영상에서 검출 상자 하단과 평면 수면의 교점으로 거리를 추정한다. 접점 ±4픽셀은 민감도 범위다. 해도 수면 마스크를 이용해 육지 뒤의 선을 자르고 계획 방향이 포함된 수면 구간을 표시한다. 산의 입체 형상과 수심, 조위, 실제 가항성을 판정하지 않는다.
- 기본 선폭 3.6m와 한쪽 여유 1.5m를 적용한다. 예상 통과 시각별 간섭을 검사하고 좌우로 2~24m 이동한 곡선 중 화면 범위와 복귀 조건을 만족하는 후보를 찾는다. 검출 누락이나 반사 오인 가능성이 있으며 실제 조타에 사용할 수 없다.
- 주소 끝에 #match, #detour, #peak를 붙여 대응 후보, 우회 후보, 위치 차이 최대 장면을 검토한다. #frame=영상번호,경과초 에서 영상 번호는 0부터 센다. 지도 드래그 시 추적을 해제하고 ‘자선 추적’으로 복귀한다.

## 오씨안 해안선과 로컬 실선 분석을 함께 재생하기

선박용 모델 파일이 없는 환경에서는 위의 prepare.py와 align.py를 실행한 후 아래 순서로 진행한다. DATA는 항차별로 분리한다. CELLS는 오씨안의 해안선 캐시 폴더다. 항적 주위의 위도_경도.json.gz 파일에 Overpass way와 geometry가 있어야 한다. MAPLIBRE는 maplibre-gl.js와 maplibre-gl.css가 있는 dist 폴더다. 프로젝트 환경의 occnet, Shapely 2, OpenCV, FFmpeg와 Node.js를 사용한다.

```sh
mkdir -p "$DATA/../results"
python3 vision.py "$DATA" --farmnet
python3 horizon.py "$DATA"
node sensor_report.cjs "$DATA" "$DATA/../results/sensor-pts.csv"
python3 review.py "$DATA" "$CELLS" "$MAPLIBRE" --horizons 55 63 60
```

- 127.0.0.1:8794에서만 재생한다. 출력은 DATA 옆 review 폴더에 보관한다. 원시 항적, 셀, 영상, 결과는 비공개로 관리한다. sensor_report.cjs는 기존 CSV를 덮어쓰지 않는다.
- horizon.py는 영상별로 원본 30프레임마다 좌우 여러 열에서 동시에 나타나는 색 변화로 높이와 기울기를 추정한다. 연안에서는 산 능선이나 물가가 수평선으로 잡힐 수 있다. 보정 범위는 이 카메라 기준으로 높이 약 30~72%, 기울기 약 ±5.7°다. 급변하면 연속 확인을 요구하고 마지막 추정 후 1.1초가 지나면 다음 유효 표본까지 투영을 보류한다. 절대 자세 검증에는 별도의 기준점과 설치각 실측이 필요하다.
- 영상별 ‘시험 경로와 카메라 보정’에서 자동 추정을 끄면 --horizons로 준 화면 높이 백분율을 사용한다. 예시 3개는 이번 항차의 수동 추정값이며 생략하면 57%다. 자동 추정 자료가 없는 기존 기록은 수동으로 열린다.
- 수면은 오씨안의 OSM 해안선 방향에서 구하고 방파제, 돌제, 잔교를 제외한다. 경계가 끊기거나 방향이 모순되면 생성을 중단한다. 수면 경계 밖이나 레이더 공백에서는 분홍색 띠를 보류한다. 실제 통항 가능 여부를 판정하지 않는다.
- ‘다음 레이더 간섭’은 기본 시험선과 선폭으로 계산한 표본을 찾는다. ‘우회 예시’는 현재 설정을 사용한다. FarmNet의 노란 원은 30프레임 간격의 비교용 접점이며 우회 계산에서 제외한다. 선박용 Fusion.csv를 불러오면 시각·위치·방위·시험선 거리·레이더·AIS를 비교한다. 검출과 우회 결과는 직접 비교할 수 없다.

### 선박 검출 결합과 수심 대조

review.py 실행 인자에 `--ship "/경로/Fusion.csv"`를 추가한다. 같은 디렉터리에 DJI-sync.csv가 있으면 원본 영상 해시를 대조한다. 원본 프레임 번호, PTS, 보정 시각과 표본 수가 일치해야 하며 같은 표본의 모든 검출 상자를 결합한다. 선박의 기존 판정은 비교용으로 표시한다. 대신 압축 해제한 OCC-Net-Replay 루트에 data/session.json과 data/vision-번호.json이 있다면 그 디렉터리를 --ship에 지정할 수도 있다. 검출은 선박의 저장 결과를 사용하며 영상 모델을 다시 실행하지 않는다.

- 실선 대조에서 필요한 해도 수심은 흘수 + 선저 여유 − 가정 조위로 계산한다. 이번 시험의 초기값은 각각 2.1 m, 0.5 m, 0 m다. 동일한 수직 기준면을 가정한다. 센서의 현재 수심은 전방 수심으로 대체하지 않는다.
- 전방 최대 180 m에서 각 선분 중점과 선폭, 양측 여유, 선분 반길이를 사용한다. 110 m 이내에 전체 폭을 뒷받침하는 수심점이 없거나 직전 해도 묶음이 20분보다 오래되면 보류한다. 주변 110 m 안의 기준 미달 수심점은 원형 제외 영역으로 취급하며 우회 곡선과 복귀 이후 경로도 같은 기준으로 검사한다. 110 m는 이번 기록의 성긴 점 간격에 맞춘 시험값이다. 실제 얕은 지대 경계와 지점 사이 수심, 조석, 파랑, 동적 침하량은 미검증이다.
- 재생 서버가 자료를 준비한 후 아래 명령으로 기본 카메라와 시험선에 대한 표본별 결과를 내보낸다. 인자 순서는 흘수, 선저 여유, 가정 조위다. 실행 중인 브라우저의 설정 변경은 반영하지 않는다. 기존 파일은 덮어쓰지 않는다. 서버를 다시 시작하면 아래 CSV를 다운로드 목록에서 열 수 있다.

```sh
node review_report.cjs "$DATA" "$DATA/../results/depth-check.csv" 2.1 0.5 0
```

### OpenSeaMap 배경 지도

실선 대조 서버에서 온라인 지도를 사용하려면 review.py 실행 명령에 `--openseamap`을 추가한다. 이 옵션이 없으면 기존 오프라인 화면과 외부 요청 제한이 유지된다.

```sh
python3 review.py "$DATA" "$CELLS" "$MAPLIBRE" --ship "$SHIP/Fusion.csv" --openseamap --port 8795
```

- ‘해도 · 항적’ 아래에서 ‘저장 지도’와 ‘OpenSeaMap’을 전환한다. 지도 중심, 확대 단계, 재생 시각과 자선 추적 설정이 유지된다.
- 온라인 모드에서는 브라우저가 현재 지도 영역의 [OpenStreetMap 배경](https://operations.osmfoundation.org/policies/tiles/)과 [OpenSeaMap 항로표지](https://wiki.openseamap.org/wiki/OpenSeaMap-dev%3AServer)를 HTTPS로 요청한다. 타일 번호로 조회 해역과 확대 단계를 알 수 있다. 영상과 센서 로그는 전송하지 않는다. 타일을 일괄 저장하지 않는다.
- 브라우저가 연결 끊김을 감지하면 저장 지도로 전환한다. 일부 타일을 받지 못하면 지도 아래의 ‘재시도’를 사용한다. 항로표지는 등록 지역과 확대 단계에 따라 다르게 보일 수 있다.
- 온라인 지도는 배경 표시용이다. 수심, 항적, AIS, 레이더와 우회 후보는 기존 항차 기록에서 가져오고 항로 계산에는 로컬 수면 경계와 해도 수심점을 사용한다.
