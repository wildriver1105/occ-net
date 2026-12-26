# 실선 데이터 등록과 검수

프로젝트 루트에서 Python 3.12로 실행한다. 원본은 그대로 두고 해시로 중복을 확인한다. 항차(voyage)는 한 번의 출항, 기록(run)은 그 항차에 속하는 카메라별·구간별 수집 단위다. [영상 항로 표시 실험](route-overlay.ko.md)에 쓸 센서 로그와 카메라 보정값도 기록에 포함한다.

## 빌드 정리 시 보존할 자료

[빌드 정리 규칙](../AGENTS.md)에 따라 검증된 최신 빌드 한 세트만 유지한다.
실선 원본 영상, 센서 로그, 해도, 모델, 보정값, 학습 데이터, 검수 이력과 항차별 분석·재생 결과는 버전과 관계없이 보존한다.
`out/`에 있거나 ZIP으로 묶여 있어도 이 자료들은 빌드 정리 대상에서 제외한다.

## 부표 v12 정리 결과

| 로컬 경로 | 내용 |
|---|---|
| `data/Buoy 5TH VERSION.v12i.yolov11/` | 원본 사진 4,765장과 원본 주석 |
| `out/buoy_routes_pre_review/` | 검수 전 변환본. out 정리 시 반드시 보존 |
| `data/buoy_review_v12.jsonl` | 46장에 대한 수정 기록 |
| `data/buoy_routes/` | [검수 후 학습 세트](buoy-routes.ko.md)와 사진별 manifest |
| `data/history/buoy-v12/` | 전체 47,683개 파일의 SHA-256 목록과 46장 검수 관련 주석·마스크·목록을 담은 review-46.zip |
| `data/sessions/catalog.sqlite3` | 기존 89개 그룹의 사진 해시와 분할, 이후 실선 기록과 검수 버전 |

원본 사진 사이에 바이트가 같은 사진은 없었다. 검수 전후의 원본 해상도 사진 사본 9,530개와 내용이 일치하는 라벨·마스크에는 APFS 복제를 적용했다. 같은 파일 내용을 디스크에서 공유하고, 한쪽을 편집하면 변경분은 독립 저장된다. 폴더별 표시 용량은 그대로 보일 수 있다. 640픽셀 학습 영상과 외관만 비슷한 연속 장면은 유지했다. 이후 변환 시에도 같은 볼륨에서 지원하면 원본 사진과 동일한 라벨에 이 방식을 사용한다. 지원하지 않는 환경에서는 별도 파일로 복사한다.

현재 카탈로그에 기존 사진을 학습 3,313장, 검증 980장, 시험 472장으로 등록했다. 새 환경에서 원본과 검수 후 manifest를 복원했다면 첫 실선 등록 전에 아래 명령으로 분할을 등록한다. 기존 사진을 실선 항차로 집계하지 않는다.

```sh
.venv/bin/python scripts/sea_trials.py index-buoy
```

## 출항 후 등록

1. 녹화를 종료하고 카탈로그 밖에 입력 폴더를 준비한다. 예를 들어 카메라 영상, 프레임 시각표, SeaTalk 수신 로그, 항로 파일, 보정 파일, 선장 메모를 하위 폴더로 구분한다. 원본 파일명과 상대 경로를 유지한다. 입력 폴더 안의 심볼릭 링크는 허용하지 않는다.
2. 기록마다 고유한 ID를 부여한다. 같은 출항의 다른 카메라와 분할 영상에는 동일한 항차 ID와 선박 ID를 사용한다. 시작 시각에 시간대를 명시한다. 아래 경로와 값은 예시다.

```sh
.venv/bin/python scripts/sea_trials.py ingest trip001-bow /Volumes/CARD/trip001/bow \
  --voyage boat01-20261214-01 --boat boat01 --started '2026-12-14T09:00:00+09:00' \
  --camera bow --mode sail --area 부산
.venv/bin/python scripts/sea_trials.py verify
```

운항 모드는 `motor`, `sail`, `mixed`, `unknown` 중 선택한다. 시작 시각은 UTC로 저장한다. 등록 도구는 영상과 센서의 시계를 자동 보정하지 않는다.

- 최초 항차 ID의 SHA-256을 10개 구간으로 나눠 학습·검증·시험을 7·2·1에 배정한다. 실제 장수 비율은 달라진다. 별도 시험 항차는 처음부터 `--split test`로 지정한다. 같은 항차의 배와 분할은 고정된다.
- 사진·영상은 지원 확장자에 대해 동일 해시가 다른 분할에 들어가면 등록을 거부한다. 재인코딩·크롭·연속 장면은 자동 판별하지 못하므로 파생본도 같은 항차로 묶는다. 중복 오류가 나면 원래 항차와 자료 출처를 확인한다.
- 새 내용은 `data/sessions/store/`에 해시별로 한 번 저장한다. `runs/<기록 ID>/raw/`는 원래 경로를 재현하는 상대 링크다. 편집은 별도 작업 폴더에서 수행한다. 같은 ID로 원본을 교체할 수 없다.

## 검수와 학습 후보

검수 때마다 해당 기록의 **전체 라벨 세트**를 별도 폴더로 준비한다. 변경분만 넣으면 이전 라벨이 최신 버전에 자동 합쳐지지 않는다. 보류 시에는 `hold`와 이유를 남긴다. 수정 후 같은 기록에 다시 검수하면 `review-0001`, `review-0002` 순으로 쌓인다.

```sh
.venv/bin/python scripts/sea_trials.py review trip001-bow /Volumes/WORK/trip001/labels \
  --decision approved --note '선수 펜스와 외부 장애물 구분 확인'
mkdir -p out
.venv/bin/python scripts/sea_trials.py inventory > out/trial-history.jsonl
.venv/bin/python scripts/sea_trials.py inventory --approved > out/trial-approved.jsonl
.venv/bin/python scripts/sea_trials.py sample --per-voyage 200 > out/trial-sample.jsonl
```

`inventory --approved`는 마지막 검수가 승인인 기록의 원본과 최종 검수본만 출력한다. 검증·시험 분할도 포함하므로 학습에 그대로 넣지 않는다. `sample`은 승인된 학습 항차의 원본 JPG·JPEG·PNG·WEBP만 해시 순서로 중복 없이 항차당 최대 200장씩 선택하는 예다. 출력의 location은 카탈로그 루트 기준이다. 라벨 대응과 품질은 별도로 검사한다. 동영상 프레임 추출과 모델 재학습은 자동으로 실행하지 않는다.

## 백업과 복원 점검

등록과 검수를 멈춘 상태에서 위 표의 모든 경로와 **data/sessions 전체**를 상대 링크가 유지되도록 다른 저장장치에 함께 백업한다. 검수 ZIP에는 원본 사진이 없고 같은 디스크의 APFS 복제만으로는 디스크 고장에 대비할 수 없다. 실선 위치와 원본은 Git에 올리지 않는다. 복원 후 프로젝트 루트에서 실행한다.

```sh
.venv/bin/python scripts/sea_trials.py verify --snapshot data/history/buoy-v12
.venv/bin/python scripts/check_buoy_routes.py --yolo
```

첫 명령은 카탈로그와 파일 해시·링크, 정리 당시 파일과 검수 ZIP 내용을 확인한다. 두 번째 명령에는 YOLO 학습 환경이 필요하다. v12와 비교할 새 변환 결과는 별도 경로에 생성한다. v12 파일을 덮어쓰면 스냅샷 검증이 실패한다.
