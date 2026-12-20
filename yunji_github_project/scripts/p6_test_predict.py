

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from importlib import import_module


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"

RESULT_PATH = ROOT / "data" / "test_results.csv"

SEQ_LENGTH = 30
STRIDE = 15

ActionMLP = import_module("p3_train_mlp").ActionMLP


def load_raw_keypoints(path):

    data = np.load(
        path,
        allow_pickle=True
    )["data"]

    df = pd.DataFrame(
        data,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    frames = []

    for _, group in df.groupby("frame", sort=True):

        group = group.sort_values("landmark")

        indices = group["landmark"].to_numpy()

        if len(group) != 33:
            continue

        if not np.array_equal(indices, np.arange(33)):
            continue

        pts = group[
            ["x", "y", "z"]
        ].to_numpy(dtype=np.float32)

        if not np.isfinite(pts).all():
            continue

        frames.append(pts)

    if not frames:
        raise ValueError("No valid keypoints found.")

    return np.asarray(frames, dtype=np.float32)


def normalize_motion(motion):

    normalized = []

    for frame in motion:

        left_hip = frame[23]
        right_hip = frame[24]

        left_shoulder = frame[11]
        right_shoulder = frame[12]

        center = (left_hip + right_hip) / 2

        shoulder_width = np.linalg.norm(
            left_shoulder - right_shoulder
        )

        if shoulder_width < 0.05:
            shoulder_width = 0.05

        normalized.append(
            (frame - center) / shoulder_width
        )

    return np.asarray(normalized, dtype=np.float32)


def extract_features(motion):

    motion = normalize_motion(motion)

    velocity = np.zeros_like(motion)

    velocity[1:] = motion[1:] - motion[:-1]

    features = np.concatenate(
        [motion, velocity],
        axis=2
    )

    return features.astype(np.float32)


def create_sequences(motion):

    features = extract_features(motion)

    sequences = []

    for start in range(
        0,
        len(features) - SEQ_LENGTH + 1,
        STRIDE
    ):

        clip = features[start:start + SEQ_LENGTH]

        sequences.append(
            clip.reshape(SEQ_LENGTH, 198)
        )

    if not sequences:
        raise ValueError("Less than 30 valid frames.")

    return np.asarray(sequences, dtype=np.float32)


def predict_video(model, device, input_path, id_to_label):

    motion = load_raw_keypoints(input_path)

    sequences = create_sequences(motion)

    X = torch.tensor(
        sequences,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():

        logits = model(X)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    # 구간별 예측 확률 평균
    avg_probabilities = probabilities.mean(dim=0)

    predicted_id = avg_probabilities.argmax().item()

    predicted_label = id_to_label[predicted_id]

    actual_label = input_path.parent.name

    result = {
        "video": input_path.name,
        "actual": actual_label,
        "predicted": predicted_label,
        "correct": actual_label == predicted_label,
        "frames": len(motion),
        "sequences": len(sequences)
    }

    for i, label in id_to_label.items():

        result[f"{label}_probability"] = (
            avg_probabilities[i].item()
        )

    print("\n------------------------------")
    print("영상:", input_path.name)
    print("실제 클래스:", actual_label)
    print("예측 클래스:", predicted_label)
    print("프레임 수:", len(motion))
    print("구간 수:", len(sequences))

    print("\n예측 확률:")

    for i, label in id_to_label.items():

        print(
            f"{label}: "
            f"{avg_probabilities[i].item():.4f}"
        )

    print(
        "\n결과:",
        "정답" if result["correct"] else "오분류"
    )

    return result


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("사용 장치:", device)

    with open(
        LABEL_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    id_to_label = {
        int(v): k for k, v in labels.items()
    }

    model = ActionMLP(
        num_classes=len(labels)
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    print("\n학습된 모델 불러오기 완료!")

    results = []

    for class_name in id_to_label.values():

        keypoint_dir = TEST_KEYPOINT_DIR / class_name

        if not keypoint_dir.is_dir():
            print("폴더 없음:", keypoint_dir)
            continue

        npz_files = sorted(
            keypoint_dir.glob("*.npz")
        )

        print(
            f"\n[{class_name}] "
            f"테스트 영상 {len(npz_files)}개"
        )

        for input_path in npz_files:

            try:

                result = predict_video(
                    model,
                    device,
                    input_path,
                    id_to_label
                )

                results.append(result)

            except Exception as e:

                print("\n예측 실패:", input_path.name)
                print("오류:", e)

    if results:

        result_df = pd.DataFrame(results)

        RESULT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        result_df.to_csv(
            RESULT_PATH,
            index=False,
            encoding="utf-8-sig"
        )

        correct_count = result_df["correct"].sum()
        total_count = len(result_df)

        accuracy = correct_count / total_count * 100

        print("\n==============================")
        print("전체 테스트 결과")
        print("==============================")

        print("테스트 영상 수:", total_count)
        print("정답 영상 수:", correct_count)
        print(f"정확도: {accuracy:.2f}%")

        print("결과 CSV:", RESULT_PATH)

    else:

        print("\n예측 가능한 테스트 영상이 없습니다.")


if __name__ == "__main__":
    main()
