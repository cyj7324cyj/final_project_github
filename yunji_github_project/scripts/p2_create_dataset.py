

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_keypoints(path):

    if path.suffix == ".npy":
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion.astype(np.float32)

        raise ValueError(f"Invalid shape: {motion.shape}")

    if path.suffix == ".npz":

        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        frames = []

        for _, group in df.groupby("frame", sort=True):

            group = group.sort_values("landmark")

            indices = group["landmark"].to_numpy()

            if len(group) != 33:
                continue

            if not np.array_equal(indices, np.arange(33)):
                continue

            pts = group[["x", "y", "z"]].to_numpy(
                dtype=np.float32
            )

            if not np.isfinite(pts).all():
                continue

            frames.append(pts)

        if not frames:
            raise ValueError(f"No valid frames: {path.name}")

        return np.asarray(frames, dtype=np.float32)

    raise ValueError(f"Unsupported file: {path}")


# 골반 중심 및 어깨 너비 기준 정규화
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

        frame_normalized = (
            frame - center
        ) / shoulder_width

        normalized.append(frame_normalized)

    return np.asarray(normalized, dtype=np.float32)


# 위치 + 시간에 따른 움직임 특징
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

        if np.isfinite(clip).all():
            sequences.append(clip.reshape(SEQ_LENGTH, 198))

    return sequences


def split_video_paths(paths, rng):

    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos.")

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():

    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.is_dir()
    )

    labels = {
        folder.name: i
        for i, folder in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    for folder in class_dirs:

        paths = sorted(
            list(folder.glob("*.npz")) +
            list(folder.glob("*.npy"))
        )

        train_paths, val_paths = split_video_paths(
            paths, rng
        )

        print(f"\nClass: {folder.name}")
        print("Train videos:", len(train_paths))
        print("Validation videos:", len(val_paths))

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths)
        ]:

            for path in selected_paths:

                try:

                    motion = load_raw_keypoints(path)
                    sequences = create_sequences(motion)

                    if not sequences:
                        print("Skipped:", path.name)
                        continue

                    if split == "train":
                        X_train.extend(sequences)
                        y_train.extend(
                            [labels[folder.name]] * len(sequences)
                        )
                    else:
                        X_val.extend(sequences)
                        y_val.extend(
                            [labels[folder.name]] * len(sequences)
                        )

                    print(
                        path.name,
                        "frames:", len(motion),
                        "sequences:", len(sequences)
                    )

                except Exception as e:
                    print("Error:", path.name, e)

    if not X_train or not X_val:
        raise RuntimeError("Dataset creation failed.")

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)

    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\n===== DATASET CREATED =====")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)
    print("Labels:", labels)


if __name__ == "__main__":
    build_dataset()
