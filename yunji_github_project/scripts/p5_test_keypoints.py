
import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

# 프로젝트 경로
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 테스트 영상 및 관절 좌표 저장 경로
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_video")
TEST_KEYPOINT_DIR = os.path.join(ROOT, "data", "test_keypoints")

# 테스트할 클래스
class_names = ["swimming", "floating", "drowning"]

mp_pose = mp.solutions.pose


def extract_3d_keypoints(video_path, output_path):

    pose_rows = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose_model:

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"영상 열기 실패: {video_path}")
            return

        frame_idx = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            if res.pose_world_landmarks:

                for i, lm in enumerate(res.pose_world_landmarks.landmark):

                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility
                    })

            frame_idx += 1

        cap.release()

    df = pd.DataFrame(
        pose_rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    if df.empty:
        print(f"관절 검출 실패: {video_path}")
        return

    np.savez(output_path, data=df.to_numpy())

    print(f"관절 좌표 저장 완료: {output_path}")


def main():

    for class_name in class_names:

        video_dir = os.path.join(TEST_VIDEO_DIR, class_name)
        keypoint_dir = os.path.join(TEST_KEYPOINT_DIR, class_name)

        os.makedirs(keypoint_dir, exist_ok=True)

        if not os.path.isdir(video_dir):
            print(f"폴더를 찾을 수 없습니다: {video_dir}")
            continue

        video_files = [
            f for f in os.listdir(video_dir)
            if f.lower().endswith(".mp4")
        ]

        print(f"\n[{class_name}] 테스트 영상 개수: {len(video_files)}")

        for video_file in sorted(video_files):

            video_path = os.path.join(video_dir, video_file)
            name = os.path.splitext(video_file)[0]

            output_path = os.path.join(
                keypoint_dir,
                name + ".npz"
            )

            print(f"Processing: {video_file}")

            extract_3d_keypoints(video_path, output_path)

    print("\n테스트 영상 관절 좌표 추출 완료!")


if __name__ == "__main__":
    main()
