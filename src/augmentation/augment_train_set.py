import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
LEVEL1_DIR = REPO_ROOT / "data" / "splits" / "level1_baseline"
OUTPUT_DIR = REPO_ROOT / "data" / "splits" / "level2_augmented"

CLASSES = ["incorrect_mask", "with_mask", "without_mask"]

SEED = 42

AUG_PER_IMAGE = 1

# augmentation settings
MAX_ANGLE = 20
MIN_SCALE = 0.8
MAX_SCALE = 1.25
MAX_SHIFT = 0.08
MIN_CONTRAST = 0.7
MAX_CONTRAST = 1.3
MAX_BRIGHTNESS = 40
MIN_SATURATION = 0.7
MAX_SATURATION = 1.3
BLUR_CHANCE = 0.4
BLUR_KERNEL = (5, 5)
NOISE_CHANCE = 0.4
MIN_NOISE = 8
MAX_NOISE = 18


def read_image(path):
    """Read one image. Stop with a clear error if it fails."""
    # np.fromfile also works with non-English characters in the path
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return image


def save_image(image, path):
    """Save one image as png. Stop with a clear error if it fails."""
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"cannot encode image: {path}")
    buffer.tofile(str(path))


def augment(image, rng):
    """Make one changed copy of an image.
    Returns the new image and the settings used, for the CSV file.
    The image size does not change.
    """
    height, width = image.shape[:2]
    params = {}

    # horizontal flip only, a vertical flip makes an upside down face
    params["flip"] = int(rng.random() < 0.5)
    if params["flip"]:
        image = cv2.flip(image, 1)

    # rotation, zoom and shift in one step
    params["angle"] = round(rng.uniform(-MAX_ANGLE, MAX_ANGLE), 1)
    params["scale"] = round(rng.uniform(MIN_SCALE, MAX_SCALE), 2)
    shift_x = rng.uniform(-MAX_SHIFT, MAX_SHIFT) * width
    shift_y = rng.uniform(-MAX_SHIFT, MAX_SHIFT) * height
    params["shift_x"] = round(shift_x, 1)
    params["shift_y"] = round(shift_y, 1)

    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), params["angle"], params["scale"])
    matrix[0, 2] += shift_x
    matrix[1, 2] += shift_y
    # the empty corners are filled with a mirror of the image, not black
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # contrast (alpha) and brightness (beta)
    params["contrast"] = round(rng.uniform(MIN_CONTRAST, MAX_CONTRAST), 2)
    params["brightness"] = round(rng.uniform(-MAX_BRIGHTNESS, MAX_BRIGHTNESS), 1)
    image = cv2.convertScaleAbs(image, alpha=params["contrast"], beta=params["brightness"])

    # saturation: change the S channel in HSV
    params["saturation"] = round(rng.uniform(MIN_SATURATION, MAX_SATURATION), 2)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * params["saturation"], 0, 255)
    image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # blur, like a low-quality camera
    params["blur"] = int(rng.random() < BLUR_CHANCE)
    if params["blur"]:
        image = cv2.GaussianBlur(image, BLUR_KERNEL, 0)

    # random noise, like a webcam in low light
    params["noise"] = 0.0
    if rng.random() < NOISE_CHANCE:
        params["noise"] = round(rng.uniform(MIN_NOISE, MAX_NOISE), 1)
        noise = rng.normal(0, params["noise"], image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return image, params


def make_preview(train_files, preview_size=128):
    """Save a preview to check the augmentation by eye."""
    # each row: the original, then 4 augmented versions
    rng = np.random.default_rng(SEED + 1)
    rows = []

    for class_name in CLASSES:
        paths = train_files[class_name]
        for index in rng.choice(len(paths), size=3, replace=False):
            original = read_image(paths[index])
            versions = [original] + [augment(original, rng)[0] for _ in range(4)]
            versions = [cv2.resize(v, (preview_size, preview_size)) for v in versions]
            rows.append(cv2.hconcat(versions))

    save_image(cv2.vconcat(rows), OUTPUT_DIR / "preview.png")


def main():
    # never write into an old output folder, old and new images must not mix
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"{OUTPUT_DIR} already exists, delete it first")

    # val, test and train of level 1 are copied as they are
    shutil.copytree(LEVEL1_DIR, OUTPUT_DIR)

    rng = np.random.default_rng(SEED)

    # the file list is made before new files are added,
    # so augmented images are not augmented again
    train_files = {}
    for class_name in CLASSES:
        train_files[class_name] = sorted((OUTPUT_DIR / "train" / class_name).glob("*.png"))

    records = []

    for class_name in CLASSES:
        for path in tqdm(train_files[class_name], desc=f"augmenting {class_name}"):
            image = read_image(path)

            for number in range(1, AUG_PER_IMAGE + 1):
                new_image, params = augment(image, rng)
                new_name = f"{path.stem}_aug{number}.png"
                save_image(new_image, path.parent / new_name)

                # one CSV row per new image, with the settings used
                records.append({
                    "new_name": new_name,
                    "source_name": path.name,
                    "class": class_name,
                    **params
                })

    pd.DataFrame(records).to_csv(OUTPUT_DIR / "augmented_images.csv", index=False)
    make_preview(train_files)

    print("\ntrain images per class (before -> after):")
    for class_name in CLASSES:
        before = len(train_files[class_name])
        after = len(list((OUTPUT_DIR / "train" / class_name).glob("*.png")))
        print(f"{class_name}: {before} -> {after}")

        # every image must have its augmented copies
        if after != before * (1 + AUG_PER_IMAGE):
            raise RuntimeError(f"{class_name}: expected {before * (1 + AUG_PER_IMAGE)} images, found {after}")

    print(f"preview saved in: {OUTPUT_DIR / 'preview.png'}")


if __name__ == "__main__":
    main()
