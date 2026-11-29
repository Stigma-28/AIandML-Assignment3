import os
import numpy as np
import pandas as pd
from glob import glob
from scipy.ndimage import uniform_filter1d   # 떨림 보정(이동평균)에 사용
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # 떨림 보정 C: 바닥 높이를 15프레임 이동평균으로 편다. 발끝 떨림이 몸 전체의 위아래 들썩임으로 옮겨 가지 않게.
    foot_y = uniform_filter1d(foot_y, size=GROUND_SMOOTH, mode="nearest")

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


# ---------------------------------------------------------------
# 추가한 부분: p1_2(높이 보정) + 떨림 보정(A+C) + 기울어짐 보정을 모두 적용
# ---------------------------------------------------------------
# 떨림 보정 A: 관절마다 5프레임 이동평균. C: 바닥 높이 15프레임 이동평균(create_height_corrected_target 안).
JOINT_SMOOTH = 5
GROUND_SMOOTH = 15

# 기울어짐 보정: 키는 파일 이름, 값은 "똑바로 서 있던" 프레임 구간이다.
# Deadlift: 정면 영상 13~15초 버티기 구간. 
# 여기에 없는 파일은 돌리지 않는다.
TILT_FIX_FRAMES = {"Deadlift": (762, 880)}  # 구간은 영상마다 직접 정한다.


def front_back_tilt_deg(seq):
    """발목 가운데→어깨 가운데 선이 세로축(+y)에서 앞뒤(z)로 기운 각도."""
    ankle = (seq[:, 27] + seq[:, 28]) / 2
    shoulder = (seq[:, 11] + seq[:, 12]) / 2
    v = shoulder - ankle
    return np.degrees(np.arctan2(v[:, 2], v[:, 1]))


def rotate_upright(seq, start, end):
    """기준 구간의 평균 기울기만큼 모든 프레임을 x축 둘레로 같은 각도 돌린다. x는 그대로."""
    theta = np.radians(front_back_tilt_deg(seq[start:end]).mean())
    c, s = np.cos(theta), np.sin(theta)
    out = seq.copy()
    y, z = seq[:, :, 1], seq[:, :, 2]
    out[:, :, 1] = y * c + z * s
    out[:, :, 2] = -y * s + z * c
    return out, np.degrees(theta)


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        # 적용 순서: ① 기울어짐 보정(원본으로 각도를 잼) → ② 떨림 보정 A → ③ 높이 보정(+C).
        # 높이는 돌리고 다듬은 뒤의 좌표로 계산해야 하므로 ③이 마지막이다.
        seq = raw_seq
        if base in TILT_FIX_FRAMES:
            seq, angle = rotate_upright(raw_seq, *TILT_FIX_FRAMES[base])
            print(f"Rotated {base} by {angle:.1f} deg")
        seq = uniform_filter1d(seq, size=JOINT_SMOOTH, axis=0, mode="nearest")
        target_seq = create_height_corrected_target(seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=60)
    raw = np.load(f"./data/processed/{base}_target.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
