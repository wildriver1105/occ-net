# 붐 내부 전동 아웃홀

[붐 단면 영상 · 8초](boom.ko.mp4) · [붐 모델](boom.blend) · [시험대 영상 · 40초](outhaul.ko.mp4) · [시험대 모델](outhaul.blend)

![마스트와 붐, 클루, 피트 클러치까지 이어지는 조작줄](boom.jpg)

**수동으로 넓은 범위를 맞춘 뒤 피트 클러치를 잠그고 붐 안의 구동기로 미세 조절한다.** 화면 왼쪽이 마스트, 오른쪽이 붐 끝이다. 실제 선박의 길이와 단면은 미확인이라 마스트와 갑판 길이를 축약했다. 붐의 옆면을 열어 내부를 보이게 했다.

## 줄을 따라가며 보기

1. **파란 조작줄**은 피트 클러치에서 데크 오거나이저와 마스트 하단 블록을 거쳐 구즈넥 쪽으로 올라간다. 붐 안에서 B를 감고 A로 돌아와 C에 고정된다. 수동 조작은 이 줄의 피트 쪽 끝으로 한다.
2. **녹색 연결줄**은 B의 몸체에서 장력 센서와 붐 끝 도르래 D를 거쳐 세일의 클루에 연결된다. 이 예시는 [Seldén의 붐 내장 배력 구조](https://support.seldenmast.com/products/pdfdownload/__file_excerpts/595-950-E-40-45.pdf.html#page=3)를 참고해 이동 도르래를 추가한 안이다. 한 가닥을 바로 피트까지 빼는 붐과는 줄 구성이 다르다.
3. **당김**에서는 로드가 들어가며 A와 B가 마스트 쪽으로 이동하고 클루는 붐 끝으로 간다. **풀림**에서는 세일이 줄을 팽팽하게 당겨 주어야 클루가 돌아온다. 약풍이나 마찰로 복귀가 멈추면 모델처럼 움직이지 않을 수 있다.

| 위치 | 로드 신장량 | 구동기 핀 간격 | A 중심 | B 중심 | 클루 당김량 |
|---|---:|---:|---:|---:|---:|
| 풀림 끝 | 45 mm | 163 mm | 300 mm | 670 mm | 0 mm |
| 중립 | 25 mm | 143 mm | 280 mm | 650 mm | 20 mm |
| 당김 끝 | 5 mm | 123 mm | 260 mm | 630 mm | 40 mm |

A와 B의 좌표는 모형의 앞쪽 기준점에서 측정한다. 줄이 늘어나거나 도르래에서 미끄러지지 않는다고 가정했다. 피트 쪽이 고정되면 파란 줄의 가변 길이는 2 × (B 위치 − A 위치)다. A와 B가 같은 거리만큼 움직이고, 그 사이를 통과하는 흰 띠는 두 배만큼 움직인다. 구동기를 멈추고 피트에서 조작줄 20 mm를 회수하면 클루가 10 mm 이동하는 배율이다.

## 육상 시험대와의 차이

![육상 시험대의 배치와 장력 계측부](preview.jpg)

시험대에서는 471 클리트가 피트의 고정 역할을 맡는다. E와 복귀추는 세일의 복귀력을 대신한다. 센서는 계측을 위해 D를 돌아온 구간에 둔다. 붐 모델에서는 추와 E를 빼고 센서를 B와 D 사이로 옮겼다. 따라서 당길 때 센서의 이동 방향도 바뀐다. D의 마찰이 있으면 두 위치의 측정값에 차이가 생긴다.

| 시험대 영상 | 관찰할 동작 |
|---|---|
| 00:00 | 전체 배치와 클루 표식 |
| 00:08 | 로드와 주황색 이동판의 연결 |
| 00:16 | A, B와 가운데 줄의 흰 띠 |
| 00:24 | D에서 바뀌는 방향과 녹색 줄 위의 센서 |
| 00:32 | E 아래로 연결한 복귀추의 높이 변화 |

## 치수와 검증 범위

| 부품 | 반영한 공칭 치수 |
|---|---|
| [Actuonix L16-50-150-12-P](https://www.actuonix.com/assets/images/datasheets/ActuonixL16Datasheet.pdf) | 수축 핀 간격 118 mm, 전체 스트로크 50 mm, 로드 지름 9 mm |
| [Harken 224](https://marintech.sg/wp-content/uploads/2023/09/Harken-2023-Catalog.pdf#page=23) · [2600](https://marintech.sg/wp-content/uploads/2022/03/Harken-2022-Catalog.pdf#page=12) | 시브 지름 22 / 57 mm, 전체 길이 약 38 / 110 mm에 맞춘 외형 |
| [Harken 471](https://marintech.sg/wp-content/uploads/2023/09/Harken-2023-Catalog.pdf#page=58) | 48 × 24 × 22 mm, 체결 중심 간격 27 mm |
| [Phidgets 3138](https://www.phidgets.com/productfiles/3138/3138_0/Documentation/3138_0_Mechanical.pdf) | 62 × 50 × 12.5 mm, 양쪽 M6 |
| [MGN12H](https://hiwin.com/wp-content/uploads/2026/08/HIWIN-Linear-Guideway-Catalog-1.pdf#page=91) | 레일 200 × 12 mm, 블록 길이 45.4 mm, 폭 27 mm, 총높이 13 mm |
| 시험판과 줄 | 1,300 × 350 × 18 mm, 두 줄 모두 지름 4 mm |

시브의 공칭 반지름을 줄 중심의 회전 반지름으로 썼다. 홈 깊이, 하우징, 연결구, 브래킷과 클루 고정구 형상은 근사했다. 부품끼리 맞물리는 면과 구멍 위치는 실측이 필요하다. 영상은 속도를 높인 기구학 시연이다. 세일 곡률과 추는 복귀 원리를 표현하며 하중이나 공력 계산을 포함하지 않는다. 전장품, 덮개, 한계 스위치, 다른 리프 라인과의 간섭은 모델 검증 범위에서 제외했다. 실제 붐의 내경, 줄 배율, 장력, 방수와 비상 해제 수단을 확인해야 한다.

[초기 기획](../automatic-winch.ko.md) · [육상 조립 안내서](../outhaul-build.ko.docx) · [부품 구매표](../outhaul-parts.ko.xlsx)

## Blender에서 보기와 재생성

Blender 5에서 파일을 열고 스페이스바를 누른다. 타임라인 1, 61, 106프레임이 각각 풀림 끝, 중립, 당김 끝이다. 전체를 고정하고 부품만 움직이는 8초 주기의 NLA 애니메이션이다. 외부 스크립트 없이 재생할 수 있다. 생성 시 두 줄의 길이와 주요 부품의 변위, 루프 양 끝, 연속 보간을 검사한다.

다음 명령은 이 디렉터리에서 모델과 영상을 다시 만든다. Blender 5, Pillow, FFmpeg와 한글 글꼴이 필요하다. macOS 외의 환경에서는 OUTHAUL_FONT에 한글 TTF 파일 경로를 지정한다.

```sh
export OUTHAUL_FRAMES="$(mktemp -d)"
blender -b --factory-startup --python-exit-code 1 -P rig.py -P shots.py
blender -b --factory-startup --python-exit-code 1 -P aboard.py -P shots.py
python3 video.py
python3 video.py --boom
```
