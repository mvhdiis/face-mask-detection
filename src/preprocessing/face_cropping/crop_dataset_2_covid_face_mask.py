from pathlib import Path

from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = REPO_ROOT / "data" / "raw" / "dataset_2_covid_face_mask"
ANNOTATION_DIR = DATASET_DIR / "annotations"
IMAGE_DIR = DATASET_DIR / "images"

OUTPUT_DIR = REPO_ROOT / "data" / "cropped" / "dataset_2"

# class id in the label file -> output folder name
CLASS_NAMES = {
    0: "with_mask",
    1: "without_mask",
    2: "incorrect_mask"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# crops with width or height smaller than this (in pixels) are skipped
MIN_SIZE = 20


def main():
    for folder in CLASS_NAMES.values():
        (OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        path for path in IMAGE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"images: {len(image_files)}")

    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    small_counts = {name: 0 for name in CLASS_NAMES.values()}
    missing_labels = 0

    for image_path in tqdm(image_files, desc="cropping faces"):
        label_path = ANNOTATION_DIR / image_path.relative_to(IMAGE_DIR).with_suffix(".txt")
        if not label_path.is_file():
            missing_labels += 1
            continue

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as error:
            print(f"cannot open image: {image_path.name} | {error}")
            continue

        width, height = image.size

        with open(label_path, "r") as file:
            lines = file.readlines()

        for index, line in enumerate(lines):
            values = line.strip().split()
            if len(values) != 5:
                continue

            try:
                class_id = int(values[0])
                x_center = float(values[1]) * width
                y_center = float(values[2]) * height
                box_width = float(values[3]) * width
                box_height = float(values[4]) * height
            except ValueError:
                continue

            if class_id not in CLASS_NAMES:
                continue

            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)

            # keep the box inside the image
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            class_name = CLASS_NAMES[class_id]

            # skip very small faces
            if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE:
                small_counts[class_name] += 1
                continue

            face = image.crop((x1, y1, x2, y2))
            output_name = f"{image_path.stem}_{index}.png"
            face.save(OUTPUT_DIR / class_name / output_name)

            class_counts[class_name] += 1

    print(f"total cropped faces: {sum(class_counts.values())}")
    for class_name, count in class_counts.items():
        print(f"{class_name}: {count} (skipped as too small: {small_counts[class_name]})")
    print(f"images without label: {missing_labels}")


if __name__ == "__main__":
    main()