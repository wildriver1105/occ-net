# Axiom과 Resonance 항로 수신

OCC-Net의 실선 센서·카메라 모드에서 현재 경유지를 지도와 영상의 참조선 및 기존 우회 후보 계산에 사용한다. 실제 조타, 항로 전송, Axiom 해도 추출 기능은 없다. 해도는 기존 `--enc` 입력으로 별도 지정한다. 경유지까지 그은 직선은 통항 가능성을 보장하지 않는다.

## macOS 자동 수집

선박용 Mac에 설치한 `local.occnet.axiom`은 계정 로그인 시 시작한다. Mac이 깨어 있고 게이트웨이와 같은 네트워크에 있으면 대시보드가 꺼져 있어도 동작한다. 화면의 입력 시작·중지는 별도 실시간 관측 연결에만 적용된다. 자동 수집만 필요할 때는 추가로 연결할 필요가 없다.

1. 매 시도마다 `seatalk.local`의 IPv4를 다시 조회하고 앱용 포트 11050으로 접속한다. 첫 인사에서 등록한 게이트웨이 ID와 프로토콜을 확인한 뒤 이 연결에만 `RAW ON`을 보낸다. 게이트웨이 ID는 다른 선박과의 혼동을 줄이기 위한 식별자다.
2. 접속 실패, 연결 종료, 12초 무응답, RAW 해제 시 2·4·8·16·30초 순으로 대기하며 재시도한다. 대기는 최대 30초이며 주소 조회와 접속에 걸리는 시간은 별도다. 30초 이상 연결되면 다음 단절 시 2초부터 다시 시작한다. 다시 연결할 때 미완성 패킷과 기존 활성 목적지는 이어받지 않는다.
3. [대시보드](http://127.0.0.1:8787/) **센서 수신**의 ‘Axiom 자동 기록’ 또는 [수집기 상태](http://127.0.0.1:8787/collector)에서 확인한다. ‘수집 중’은 RAW 구독이 확인된 상태다. 항로가 실제로 전송됐는지는 각 PGN 건수로 구분한다. 자동 수집기는 송신원별로 모두 기록하며 어느 한 장비도 조타·경로 계산용으로 선택하지 않는다.

기록 폴더는 `~/Library/Application Support/OCC-Net/axiom/`이다. `status.json`은 최신 연결 상태이고 UTC 시각으로 만든 세션별 폴더의 `gateway.jsonl`에는 항로 원본 프레임과 게이트웨이 진단 정보가, `navigation.jsonl`에는 해석한 PGN 129283·129284·129285가 저장된다. 연결 전이나 단절 중에 전송된 데이터는 복구되지 않는다. 파일은 자동 삭제하지 않으며 디스크 여유 공간이 1 GiB 미만이면 기록을 보류하고 재시도한다.

### 설치와 관리

최초 설치 시 `hello.id`의 6자리 값을 사용한다. 아래 첫 명령의 예시 ID는 실제 값으로 교체한다. 설치 스크립트는 실행에 필요한 모듈을 사용자 전용 폴더에 복사한다. 소스 수정 후에는 두 번째 명령으로 기존 ID를 유지해 갱신한다. Python 실행 경로가 바뀐 경우에도 갱신한다.

```sh
.venv/bin/python scripts/install_axiom_collector.py --gateway-id abc123
.venv/bin/python scripts/install_axiom_collector.py
```

이번 로그인 동안 중지하거나 다시 시작할 때는 각각 아래 명령을 사용한다. 로그인 시 자동 실행까지 중지하려면 중지 후 해당 plist를 LaunchAgents 폴더 밖으로 옮긴다.

```sh
launchctl bootout "gui/$(id -u)/local.occnet.axiom"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/local.occnet.axiom.plist"
```

## 대시보드에서 직접 연결

```sh
uv run --locked occnet bev --axiom
```

[로컬 화면](http://127.0.0.1:8787/)의 **입력 연결 → 실선 · 센서**에 `seatalk.local` 또는 현재 IPv4와 포트 11050을 입력한다. macOS에서 `dns-sd -G v4 seatalk.local`로 주소를 확인할 수 있다. CLI에서 바로 연결하려면 `--host seatalk.local`을 추가한다. 이 수동 연결은 별도 앱 슬롯을 사용하며 재접속은 백그라운드 자동 수집기에서 처리한다. Resonance의 브리지 전용 11051 연결은 그대로 둔다. OCC-Net은 앱용 연결 한 개에서만 `RAW ON`을 요청한다. 처음부터 센서 데이터가 오지 않으면 Resonance의 `GET http://127.0.0.1:8002/ap/status`에서 connected와 seatalkOk를 따로 확인한다.

1. **센서 수신**에서 RAW 응답과 송신원(SRC)을 본다. Axiom에서 정상적인 안내 시작, 경유지 전환, 종료를 관찰하며 화면과 대조한다. 장비가 두 대라면 각각 확인한다. `GET http://127.0.0.1:8002/ap/devices`는 기존에 수집한 목록이므로 현재 장비를 보장하지 않는다. 재부팅 시 주소가 바뀔 수 있다.
2. [상태 JSON](http://127.0.0.1:8787/state)의 `axiom.sources`에서 129283의 부호 있는 XTE(m), 129284의 WP 번호·위경도·거리(m)·방위(°)와 진북/자북 기준, 129285의 마지막 항로 페이지·시작 번호·경유지 목록을 확인한다. 수신 시각은 서버 Unix 초다. 안내 전환과 동시에 바뀌는 송신원을 확인할 수 없으면 관찰 모드를 유지한다.
3. 확인한 SRC를 선택해 다시 실행한다. 아래 23은 예시다. 각 명령은 별개 실행이다.

```sh
uv run --locked occnet bev --axiom-src 23
uv run --locked occnet bev --resonance --axiom
```

첫 명령은 선택한 SRC의 129284만 사용한다. 두 번째는 Axiom을 관찰하면서 로컬 Resonance의 `GET /api/destination`(포트 8001)을 1초마다 조회한다. Resonance의 `route[pointIndex]`는 경도·위도 순이며 단일 목적지는 destLat·destLon을 쓴다. Resonance에 저장해 둔 목적지가 재시작 후에도 남을 수 있으므로 화면에서 확인한다. 이 입력이 오씨안 앱과 동기화되는지는 별도 확인이 필요하다.

## 데이터가 끊기거나 충돌할 때

- `--axiom-src`, `--resonance`, `--route` 중 하나만 선택한다. 외부 목적지를 선택하면 OCC-Net의 수동 목적지 변경은 차단된다. 자동으로 다른 입력으로 넘어가지 않는다. `--axiom` 단독은 관찰 전용이다.
- 129284가 5초간 갱신되지 않으면 참조선을 내린다. 같은 SRC의 129283 종료 신호가 오면 즉시 해제하며 종료가 풀린 뒤 새 129284가 있어야 재개된다. WP 변경은 플로터를 따른다. 129285만으로 활성 항로나 다음 WP를 추정하지 않는다.
- 129284·129285는 SRC·DST·PGN·순서별로 1초 안에 조립한다. 여러 129285 메시지를 전체 항로로 합치지 않는다. 로그는 `out/bev/<세션>/gateway.jsonl`에 항로 원시 프레임과 센서, `bev.jsonl`에 처리 결과를 남긴다. 영상 재생은 기존 파일 항로를 사용한다.
- Resonance가 비활성·도착·조회 오류 상태이거나 조회 시작 후 3초 넘게 결과가 갱신되지 않으면 목적지를 사용하지 않는다. 자선 위치와 자세는 계속 SeaTalk 입력이 필요하다. 기존 직선 참조 범위는 20 km다. 방위는 자선과 경유지 좌표에서 계산하고 PGN의 자북 값을 진북으로 간주하지 않는다.
- 수신 만료와 조립 제한은 초기 시험값이다. 실선 로그에서 주기와 누락률을 확인한다. [Raymarine 송신 목록](https://docs.raymarine.com/81406/en-US/latest/NMEA2000PGNSupport-946047B8.html)과 [CANboat 필드 정의](https://canboat.github.io/canboat/canboat.html#PGN-129284)를 참고한다.

## 장비 없이 검증하거나 실선 로그를 다시 확인할 때

게이트웨이의 첫 인사에서 이름, 프로토콜 1, 앱용 연결과 RAW 기능을 확인한 뒤 해당 소켓에만 `RAW ON`을 보낸다. 제품 정보가 자발적으로 도착하면 SRC 옆에 표시한다. 장비 조회 명령은 보내지 않는다. `pgnseen`은 부팅 후 한 번이라도 본 항로 PGN 목록이다. 이 목록만으로는 현재 송신원이나 안내 상태를 알 수 없다.

- CAN 상태는 5초마다 도착하는 `canhealth`의 누적 프레임 수를 이전 값과 비교한다. `rxMissed`는 CAN 누락, `netDrops`는 게이트웨이 전체 TCP 전송 누락이다. 실시간 참조선의 5초 만료와 별개로 RAW 연결은 12초 무수신 시 종료한다.
- 동일한 종류의 GPS나 헤딩 송신원이 여럿이면 위치 융합을 보류하고 관찰과 기록을 계속한다. 선박 설정의 `sensors.sources`에서 종류별 번호를 지정한다. 항로용 `--axiom-src`와 위치 송신원은 다를 수 있다.
- 대시보드로 이미 수집 중이면 같은 세션의 `gateway.jsonl`을 분석한다. 별도 기록기만 사용할 때는 첫 번째 명령으로 수집하고 Ctrl+C로 종료한다. 원본 로그에는 위치가 포함되므로 로컬에서 관리한다.

```sh
uv run --locked occnet route record seatalk.local --axiom -o out/gateway.jsonl
uv run --locked occnet route axiom-log out/gateway.jsonl
uv run --locked occnet route axiom-log tests/fixtures/axiom-synthetic.jsonl
```

검사기는 단일 세션에서 SRC별 완성 메시지 수, 연속 목적지 변경 수, 안내 중 종료 신호 수, 129284 최대 수신 간격(초), 항로 페이지 수와 마지막 페이지 크기를 요약한다. `errors`는 잘못된 프레임·해석 실패·조립 만료 횟수이며, `incomplete`는 파일 끝에서 아직 조립 중인 묶음 수다. 원시 프레임이 없는 통계 로그나 GPX 항적에서 활성 항로를 복원하지 않는다.

마지막 명령은 OpenCPN N2KParser로 만든 메시지를 SeaTalk 게이트웨이의 `n2k::rawJson`으로 직렬화한 합성 프레임 19개를 사용한다. SRC 9의 경유지 7 → 8 전환 1회와 종료 1회, 오류 0건이 기대값이다. 합성 시각과 번호는 실제 장비 설정값이 아니다.

모의 수신 시험은 `.venv/bin/python -m unittest discover -s tests -p test_axiom.py`로 실행한다.
