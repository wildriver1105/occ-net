# 선박 Mac에서 관측 기록하기

같은 선내 Wi-Fi에서 [OCC-Net](https://occ-net.local/)을 연다. nav.local과 같은 선내 인증기관을 사용한다. 선박 Mac의 로그인 세션과 전원은 유지한다. 웹 브라우저를 닫아도 launchd가 수집기를 유지한다. 전원이 끊기거나 로그아웃한 동안은 기록할 수 없다.

## 관측 한 건 저장

1. 화면에서 SeaTalk, 레이더, RayNet 영상, 앱 GPS 상태와 아래쪽의 마지막 저장 시각을 확인한다. 원본 파일은 버튼과 독립적으로 계속 쌓인다.
2. **관측 시작**을 누른다. 시작 시각은 Mac 시계 기준이며 다른 화면도 같은 관측 상태를 공유한다.
3. **관측 정지**를 누른다. 정리 중에도 다음 관측을 시작할 수 있다. 압축과 CRC 검증이 끝나면 최근 파일 이름이 표시된다. 같은 네트워크에서 페이지에 접속할 수 있는 사람은 구간을 시작하거나 종료할 수 있다. 신뢰하는 선내 네트워크에서만 사용한다.
4. Finder에서 **이동 → 폴더로 이동**으로 `~/Library/Application Support/OCC-Net/voyage/observations`를 연다. 파일명은 UTC, 화면은 한국 시각이다. 영상이 아직 열려 있으면 해당 구간을 닫은 뒤 ZIP을 완성한다. 디스크 여유가 20 GiB 미만이면 영상 수집과 ZIP 생성을 보류한다.

## 기록 내용

| 파일 | 기준과 용도 |
| --- | --- |
| manifest.json | 시작 포함, 종료 미포함. 각 스트림의 행 수와 시간 범위, 포함된 해도와 영상 목록 |
| seatalk.jsonl | 이 Mac에서 받은 SeaTalk 메시지와 원시 PGN, 수신 시각과 순번. 선박 GPS는 position, 장비 시각은 systime |
| bridge.jsonl | 같은 게이트웨이를 사용하는 Resonance의 별도 수신 기록. 중복에 유의 |
| radar.jsonl | 송신 장비의 멀티캐스트 UDP 원문을 Base64로 보존. 송신 상태 제어 없음 |
| positions.jsonl | 약 2초 간격의 선박 GPS, 연결된 경우 앱 위치, nav.local AIS 표적. 각 표적의 원래 위치 시각은 posAt |
| bev.jsonl | 관측 시점의 자세, 항법 상태와 앱 입력 상태 |
| charts/chart-*.json | 관측 시작 직전과 관측 중 갱신된 nav.local 해도 조회 결과. timestamp는 조회 시각이며 수로 측량일과 다르다 |
| video/ray-*/ | 수신된 경우 구간과 겹치는 RayNet MKV 원본 세그먼트 전체와 패킷 수신 시각 CSV. 키프레임 보존을 위해 양 끝에 구간 밖 영상이 포함될 수 있다 |

`timestamp`는 Unix UTC 초다. 저장 순번은 Mac이 수신한 이후에 부여한다. 연속 순번만으로 게이트웨이나 카메라 상류의 무손실을 입증할 수 없다. CAN 누락과 네트워크 누락은 게이트웨이 부팅 이후의 누적 수치다. 마지막 시각, 최대 수신 간격과 함께 확인한다. 화면 하단 검증은 완결된 JSONL 행을 읽는다.

원본은 `~/Library/Application Support/OCC-Net` 아래의 `axiom`과 `voyage`에 있다. ZIP과 원본은 같은 디스크에 있으므로 항해 후 별도 매체에 백업한다. 이 자료에는 위치와 항적이 포함된다.

## 해도와 영상

기본 지도는 Resonance의 벡터 타일을 이용한다. 국립해양조사원 해도 객체와 수심은 nav.local의 항로 엔진에서 받는다. 선박 중심 경위도 ±0.09° 범위의 수심과 겹치는 벡터 격자를 조회한다. 선박 이동이나 시간 경과에 따라 갱신한다. 수심에는 조위 보정을 적용하지 않는다. 화면에 보이지 않는 영역이나 빈 레이어를 안전한 수역으로 해석하지 않는다. 이 화면은 실험용이며 조타 명령을 보내지 않는다.

네트워크 카메라는 자동으로 연결을 다시 시도한다. USB 카메라는 사용하지 않는다. RayNet 영상이 실제로 들어올 때 선박 Mac의 `voyage/viewer-code.txt`를 확인해 영상 표시를 잠금 해제한다. 외부에 코드를 공유하지 않는다. 영상만 중지하거나 재개할 때는 저장소의 `scripts/voyage/영상기록-중지.command` 또는 `영상기록-시작.command`를 사용한다.

## 나중에 영상과 앱 항적 대조

[오씨안 연결 안내](osean.ko.md)를 따른다. 앱이 연결되지 않아도 항해 종료 후 시간 정보가 있는 오씨안 GPX와 원본 카메라 파일을 따로 보관한다. 카메라 시각, 시간대와 기준 시계의 차이를 남긴다. 파일 복사 시각은 촬영 시각으로 쓰지 않는다.

```sh
.venv/bin/python scripts/voyage/align.py original.mp4 --gpx osean.gpx \
  --observation obs-example.zip --out aligned-example
```

ffprobe가 읽은 creation_time과 실제 촬영 시작이 다른 경우 첫 프레임 시각을 `--start 2026-12-24T12:30:00+09:00`처럼 지정한다. 이 시각은 형식 예시다. 보정은 초 단위 `--offset`과 선형 드리프트 `--ppm`을 사용한다. 프레임 표시 시각은 각 PTS로 계산한다. 시간대 정보가 없으면 추측하지 않는다. 기본적으로 5초보다 먼 GPX 표본은 빈칸으로 둔다. `frames.csv`에 프레임 번호, 시각, 가장 가까운 항적과 원본 행 번호, 시차가 들어간다. `alignment.json`에서 일치 건수를 먼저 확인한다.

## 이 Mac의 배포 구성

설치 도구는 이 Mac의 기존 OCC-Net 런타임, 인증서와 인접한 Resonance, osean 체크아웃을 사용한다. launchd 서비스 이름은 `local.occnet.*`이다. UI만 갱신할 때는 `.venv/bin/python scripts/voyage/install.py lan`을 사용한다. 활성 수집기를 재설치하면 연결이 끊어질 수 있다. 선박 원본 자료와 인증서, QR 및 영상 코드는 저장소 밖에 둔다.
