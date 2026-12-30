import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = REPO_ROOT / "data" / "raw" / "dataset_4_medical_mask"
ANNOTATION_DIR = DATASET_DIR / "annotations"
IMAGE_DIR = DATASET_DIR / "images"

OUTPUT_DIR = REPO_ROOT / "data" / "cropped" / "dataset_4"

# class name in the json file -> output folder name
CLASS_NAMES = {
    "face_with_mask": "with_mask",
    "face_with_mask_incorrect": "incorrect_mask",
    "face_no_mask": "without_mask"
}

# crops with width or height smaller than this (in pixels) are skipped
MIN_SIZE = 20


def main():
    for folder in CLASS_NAMES.values():
        (OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)

    json_files = sorted(ANNOTATION_DIR.glob("*.json"))
    print(f"annotation files: {len(json_files)}")

    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    small_counts = {name: 0 for name in CLASS_NAMES.values()}
    missing_images = 0

    for json_file in tqdm(json_files, desc="cropping faces"):
        with open(json_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        # the image is missing if it was moved as a duplicate
        image_path = IMAGE_DIR / data["FileName"]
        if not image_path.is_file():
            missing_images += 1
            continue

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as error:
            print(f"cannot open image: {image_path.name} | {error}")
            continue

        width, height = image.size

        for i, annotation in enumerate(data["Annotations"]):
            class_name = CLASS_NAMES.get(annotation["classname"])
            # skip other classes like hat or sunglasses
            if class_name is None:
                continue

            x1, y1, x2, y2 = annotation["BoundingBox"]

            # keep the box inside the image
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            # skip very small faces
            if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE:
                small_counts[class_name] += 1
                continue

            face = image.crop((x1, y1, x2, y2))
            output_name = f"{Path(data['FileName']).stem}_{i}.png"
            face.save(OUTPUT_DIR / class_name / output_name)

            class_counts[class_name] += 1

    print(f"total cropped faces: {sum(class_counts.values())}")
    for class_name, count in class_counts.items():
        print(f"{class_name}: {count} (skipped as too small: {small_counts[class_name]})")
    print(f"missing images: {missing_images}")


if __name__ == "__main__":
    main()