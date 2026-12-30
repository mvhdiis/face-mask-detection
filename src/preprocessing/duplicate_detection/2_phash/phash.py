import shutil
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = REPO_ROOT / "data" / "raw"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PREVIEW_DIR = OUTPUT_DIR / "phash_duplicates"
DUPLICATES_CSV = OUTPUT_DIR / "phash_duplicates.csv"

DATASETS = {
    "dataset_1": RAW_DIR / "dataset_1_andrewmvd" / "images",
    "dataset_2": RAW_DIR / "dataset_2_covid_face_mask" / "images",
    "dataset_3": RAW_DIR / "dataset_3_mafa" / "images",
    "dataset_4": RAW_DIR / "dataset_4_medical_mask" / "images"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# two photos are a candidate pair if their hash distance is this value or less
MAX_DISTANCE = 6


class BKNode:
    def __init__(self, value, index):
        self.value = value
        # photos with the same hash are saved in the same node
        self.indices = [index]
        # key = distance to this node, value = child node
        self.children = {}


class BKTree:
    # tree for fast search of similar hashes
    def __init__(self):
        self.root = None

    def add(self, value, index):
        if self.root is None:
            self.root = BKNode(value, index)
            return

        node = self.root
        while True:
            distance = value - node.value

            if distance == 0:
                node.indices.append(index)
                return

            if distance not in node.children:
                node.children[distance] = BKNode(value, index)
                return

            node = node.children[distance]

    def search(self, value, max_distance):
        # return (index, distance) of all hashes close to the value
        results = []
        if self.root is None:
            return results

        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = value - node.value

            if distance <= max_distance:
                for index in node.indices:
                    results.append((index, distance))

            # only children in this distance range can have a match
            low = distance - max_distance
            high = distance + max_distance
            for edge, child in node.children.items():
                if low <= edge <= high:
                    stack.append(child)

        return results


def calculate_phash(path):
    with Image.open(path) as image:
        return imagehash.phash(image.convert("RGB"))


def collect_images():
    images = []
    for dataset_name, folder in DATASETS.items():
        if not folder.exists():
            print(f"folder not found: {folder}")
            continue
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
        old_labels = {
            (row["image_1"], row["image_2"]): row["is_similar"]
            for _, row in old_df.iterrows()
        }

    images = collect_images()
    print(f"images to compare: {len(images)}")

    records = []
    hashes = []

    for item in tqdm(images, desc="hashing images"):
        try:
            phash = calculate_phash(REPO_ROOT / item["path"])
        except Exception as error:
            print(f"error: {item['path']} | {error}")
            continue
        records.append({**item, "phash": str(phash)})
        hashes.append(phash)

    pd.DataFrame(records).to_csv(OUTPUT_DIR / "image_hashes.csv", index=False)

    # compare each photo with the photos that are already in the tree
    tree = BKTree()
    candidates = []

    for i, current_hash in enumerate(tqdm(hashes, desc="comparing hashes")):
        for j, distance in tree.search(current_hash, MAX_DISTANCE):
            pair = (records[j]["path"], records[i]["path"])
            candidates.append({
                "image_1": records[j]["path"],
                "image_2": records[i]["path"],
                "dataset_1": records[j]["dataset"],
                "dataset_2": records[i]["dataset"],
                "phash_distance": distance,
                "is_similar": old_labels.get(pair, 1)
            })
        tree.add(current_hash, i)

    result = pd.DataFrame(candidates)
    if not result.empty:
        result = result.sort_values("phash_distance", kind="stable").reset_index(drop=True)
    result.to_csv(DUPLICATES_CSV, index=False)

    # copy candidate photos to one folder to check them
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for index, row in result.iterrows():
        # row number in the csv file (row 1 is the header)
        row_number = index + 2
        pair_images = [
            (row["image_1"], row["dataset_1"]),
            (row["image_2"], row["dataset_2"])
        ]
        for image_path, dataset_name in pair_images:
            source = REPO_ROOT / image_path
            new_name = f"row{row_number}_{dataset_name}_{source.name}"
            shutil.copy2(source, PREVIEW_DIR / new_name)

    print(f"images processed: {len(records)}")
    print(f"candidate pairs: {len(result)}")


if __name__ == "__main__":
    main()