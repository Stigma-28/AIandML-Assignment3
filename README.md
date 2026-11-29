# AIandML-Assignment3: 3D Motion Data Post-Processing

직접 촬영한 데드리프트 영상에서 MediaPipe Pose로 33관절 3D 키포인트를 추출하고, 수업 코드의 높이 보정(p1_2)에 떨림 보정과 기울어짐 보정을 더한 코드입니다.

## 파일 구성

| 경로 | 내용 |
| --- | --- |
| `scripts/p1_create_raw_keypoints.py` | 촬영 영상에서 3D 키포인트 추출. 아이폰 세로 영상이 눕혀 읽히지 않도록 회전 설정 한 줄(`cv2.CAP_PROP_ORIENTATION_AUTO`)을 추가함 |
| `scripts/p1_2_post_processing.py` | 높이 보정 + 떨림 보정 + 기울어짐 보정 (최종판) |
| `utils/viser_test.py` | 수업에서 받은 3D 시각화 코드 (수정 없음) |
| `images_and_videos/` | 원본 촬영 영상(앞모습), viser 캡처와 화면 녹화 |

## 실행 방법

환경: Python 3.11, `pip install -r requirements.txt` (mediapipe 0.10.21, numpy 1.26.4, pandas 2.3.3, scipy 1.17.1, opencv-contrib-python 4.11.0, viser 1.1.1, pytubefix, tqdm)

저장소 맨 위 폴더에서 실행합니다.

1. `images_and_videos/원본 영상.mp4`를 `data/raw_videos/Deadlift.mp4`로 복사하고 `scripts/p1_create_raw_keypoints.py`의 `video_list`를 `["Deadlift.mp4"]`로 바꿉니다.
   파일 이름의 `Deadlift`는 기울어짐 보정 구간을 찾는 이름이므로 그대로 둡니다.
2. `python scripts/p1_create_raw_keypoints.py` → `data/raw_keypoints/Deadlift.npz`
3. `python scripts/p1_2_post_processing.py` → `data/processed/Deadlift_raw.npy`, `Deadlift_target.npy`, `Deadlift_target.csv`. 끝나면 viser(http://localhost:8080)로 결과를 재생합니다.

`images_and_videos/`의 영상은 원본을 다시 압축한 것이라 추출 결과가 원본으로 계산한 숫자와 조금 다를 수 있습니다.

## 후처리 순서 (`p1_2_post_processing.py`)

1. 기울어짐 보정: 13~15초(762~879프레임) 똑바로 서 있는 구간에서 발목 가운데→어깨 가운데 선의 앞뒤 기울기 평균(-20.8°)을 잽니다. 모든 프레임을 x축 둘레로 그 각도만큼 돌립니다. 기준 구간은 영상마다 직접 정해야 해서 `TILT_FIX_FRAMES`에 적힌 `Deadlift` 영상에만 적용됩니다.
2. 떨림 보정 A: 관절마다 5프레임 이동평균을 냅니다.
3. 높이 보정(p1_2) + 떨림 보정 C: 프레임마다 낮은 쪽 발끝 높이를 빼서 바닥을 0에 맞추되, 그 발끝 높이를 15프레임 이동평균으로 편 뒤 뺍니다.

## 결과 (보정 전 = p1_2만 적용)

| 지표 | 보정 전 | 최종 |
| --- | --- | --- |
| 한 프레임 최대 이동 | 17.9cm | 6.9cm |
| 떨림 | 10.88 mm/frame² | 2.52 mm/frame² |
| 몸 위아래 흔들림 최대 | 5.53cm | 1.03cm |
| 앞뒤 기울기 (0~0.9초 평균) | -24.1° | -3.3° |

- 한 프레임 최대 이동: 한 프레임 사이에 가장 많이 움직인 관절의 이동 거리.
- 떨림: 관절의 프레임 간 이동량이 다음 프레임에서 얼마나 바뀌는지의 평균.
- 몸 위아래 흔들림: 골반 높이의 프레임 간 변화 중 최댓값.
- 회전만 적용하면 흔들림이 5.53 → 7.15cm로 커집니다. 돌리면서 발끝의 앞뒤(z) 떨림(10.9mm)이 높이(y) 쪽으로 섞여 바닥 높이 떨림이 3.69 → 5.33mm로 커지기 때문입니다. 최종판에서는 떨림 보정 C가 이를 다시 줄입니다.

## 한계

- 343·500프레임에서 다리 모양이 한 프레임 만에 바뀌는 문제는 고치지 못했습니다.
- 떨림 보정 C 때문에 548개 값이 바닥 밑으로 내려가 0으로 눌렸습니다(최대 3.1cm).
- 기울어짐 보정 각도는 서 있는 구간을 기준으로 카메라 각도를 추정한 값입니다.

## images_and_videos/

- `원본 영상.mp4`: 촬영 원본. 위치 정보 등 메타데이터와 소리를 지우고 다시 압축했습니다.
- `영상_전체_비스듬히.mp4`, `영상_떨림구간_확대_0.5배속.mp4`: 왼쪽 보라 = 최종, 오른쪽 파랑 = 보정 전. 확대 영상은 913~1011프레임입니다.
- 사진은 보정을 적용한 순서대로 번호를 붙였습니다.
  - `01_*`, `02_*`: 추출 직후(MediaPipe 기본 보정만 적용).
  - `03_*`, `04_*`: p1_2 적용 전후. 분홍 = p1_2 적용 후, 파랑 = 적용 전.
  - `05_*`, `06_*`: 기울어짐 보정 첫 시도 화면.
  - `07_*`~`12_*`: 보정 전(p1_2만)과 최종 비교. 사람의 오른쪽 옆에서 본 모습입니다. 서있음 = 30프레임, 가장숙임 = 298프레임.
  - `13_앞모습_서있음_최종vs보정전.png`: 앞에서 본 모습이라 왼쪽이 최종, 오른쪽이 보정 전입니다.
