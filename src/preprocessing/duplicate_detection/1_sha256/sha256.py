import hashlib
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = REPO_ROOT / "data" / "raw"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PREVIEW_DIR = OUTPUT_DIR / "sha256_duplicates"
DUPLICATES_CSV = OUTPUT_DIR / "sha256_duplicates.csv"

DATASETS = {
    "dataset_1": RAW_DIR / "dataset_1_andrewmvd" / "images",
    "dataset_2": RAW_DIR / "dataset_2_covid_face_mask" / "images",
    "dataset_3": RAW_DIR / "dataset_3_mafa" / "images",
    "dataset_4": RAW_DIR / "dataset_4_medical_mask" / "images"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def calculate_sha256(path):
    # read the file in 1 MB parts, so big files do not use too much memory
    sha256 = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def collect_images():
    images = []
    for dataset_name, folder in DATASETS.items():
        if not folder.exists():
            print(f"folder not found: {folder}")
            continue
        # sorted, so the first photo of each group is always the same
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append({
                    "dataset": dataset_name,
                    "path": path.relative_to(REPO_ROOT).as_posix()
                })
    return images


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # load old is_similar values, so they are not lost when the script runs again
    old_labels = {}
    if DUPLICATES_CSV.exists():
        old_df = pd.read_csv(DUPLICATES_CSV)
        old_labels = dict(zip(old_df["sha256"], old_df["is_similar"]))

    images = collect_images()
    print(f"total images: {len(images)}")

    records = []
    groups = defaultdict(list)

    for item in tqdm(images, desc="hashing images"):
        try:
            sha = calculate_sha256(REPO_ROOT / item["path"])
        except Exception as error:
            print(f"error: {item['path']} | {error}")
            continue
        records.append({**item, "sha256": sha})
        groups[sha].append(item)

    # a group with 2 or more photos is a duplicate group
    duplicate_groups = []
    for sha, group in groups.items():
        if len(group) > 1:
            duplicate_groups.append({
                "sha256": sha,
                "count": len(group),
                "paths": " | ".join(x["path"] for x in group),
                "datasets": " | ".join(sorted({x["dataset"] for x in group})),
                "is_similar": old_labels.get(sha, 1)
            })

    pd.DataFrame(records).to_csv(OUTPUT_DIR / "image_hashes.csv", index=False)
    pd.DataFrame(duplicate_groups).to_csv(DUPLICATES_CSV, index=False)

    # copy duplicate photos to one folder to check them
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for group_number, group in enumerate(duplicate_groups, start=1):
        for image_number, image_path in enumerate(group["paths"].split(" | "), start=1):
            source = REPO_ROOT / image_path
            new_name = f"group{group_number}_{image_number}{source.suffix.lower()}"
            shutil.copy2(source, PREVIEW_DIR / new_name)

    print(f"images processed: {len(records)}")
    print(f"duplicate groups: {len(duplicate_groups)}")


if __name__ == "__main__":
    main()