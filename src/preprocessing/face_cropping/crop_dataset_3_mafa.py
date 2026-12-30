import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = REPO_ROOT / "data" / "raw" / "dataset_3_mafa"
ANNOTATION_DIR = DATASET_DIR / "annotations"
IMAGE_DIR = DATASET_DIR / "images"

OUTPUT_DIR = REPO_ROOT / "data" / "cropped" / "dataset_3"

# class name in the xml file -> output folder name
CLASS_NAMES = {
    "masked_face": "with_mask",
    "unmasked_face": "without_mask",
    "incorrectly_masked_face": "incorrect_mask"
}

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# crops with width or height smaller than this (in pixels) are skipped
MIN_SIZE = 20


def find_image(xml_file):
    # the image has the same name as the xml file
    for extension in IMAGE_EXTENSIONS:
        for suffix in (extension, extension.upper()):
            path = IMAGE_DIR / (xml_file.stem + suffix)
            if path.is_file():
                return path
    return None


def main():
    for folder in CLASS_NAMES.values():
        (OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)

    xml_files = sorted(ANNOTATION_DIR.glob("*.xml"))
    print(f"annotation files: {len(xml_files)}")

    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    small_counts = {name: 0 for name in CLASS_NAMES.values()}
    missing_images = 0

    for xml_file in tqdm(xml_files, desc="cropping faces"):
        root = ET.parse(xml_file).getroot()

        # the image is missing if it was moved as a duplicate
        image_path = find_image(xml_file)
        if image_path is None:
            missing_images += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"cannot read image: {image_path.name}")
            continue

        image_height, image_width = image.shape[:2]

        for i, obj in enumerate(root.findall("object")):
            face_type = obj.findtext("name")
            if face_type not in CLASS_NAMES:
                continue

            bbox = obj.find("bndbox")
            if bbox is None:
                continue

            xmin = int(float(bbox.findtext("xmin")))
            ymin = int(float(bbox.findtext("ymin")))
            xmax = int(float(bbox.findtext("xmax")))
            ymax = int(float(bbox.findtext("ymax")))

            # keep the box inside the image
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(image_width, xmax)
            ymax = min(image_height, ymax)

            face = image[ymin:ymax, xmin:xmax]
            if face.size == 0:
                continue

            class_name = CLASS_NAMES[face_type]

            # skip very small faces
            face_height, face_width = face.shape[:2]
            if face_width < MIN_SIZE or face_height < MIN_SIZE:
                small_counts[class_name] += 1
                continue

            output_name = f"{xml_file.stem}_{i}.png"
            cv2.imwrite(str(OUTPUT_DIR / class_name / output_name), face)

            class_counts[class_name] += 1

    print(f"total cropped faces: {sum(class_counts.values())}")
    for class_name, count in class_counts.items():
        print(f"{class_name}: {count} (skipped as too small: {small_counts[class_name]})")
    print(f"missing images: {missing_images}")


if __name__ == "__main__":
    main()