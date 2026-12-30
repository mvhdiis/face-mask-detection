from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = REPO_ROOT / "data" / "raw"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
EMBEDDINGS_FILE = OUTPUT_DIR / "dinov2_embeddings.npy"
IMAGES_CSV = OUTPUT_DIR / "dinov2_images.csv"

DATASETS = {
    "dataset_1": RAW_DIR / "dataset_1_andrewmvd" / "images",
    "dataset_2": RAW_DIR / "dataset_2_covid_face_mask" / "images",
    "dataset_3": RAW_DIR / "dataset_3_mafa" / "images",
    "dataset_4": RAW_DIR / "dataset_4_medical_mask" / "images"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

BATCH_SIZE = 8


def collect_images():
    images = []
    for dataset_name, folder in DATASETS.items():
        if not folder.exists():
            print(f"folder not found: {folder}")
            continue
        # sorted, so the order is always the same
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append({
                    "dataset": dataset_name,
                    "path": path.relative_to(REPO_ROOT).as_posix()
                })
    return images


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    images = collect_images()
    print(f"total images: {len(images)}")

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])

    embeddings = []
    valid_images = []

    for start in tqdm(range(0, len(images), BATCH_SIZE), desc="extracting embeddings"):
        batch_tensors = []
        batch_items = []

        for item in images[start:start + BATCH_SIZE]:
            try:
                with Image.open(REPO_ROOT / item["path"]) as image:
                    batch_tensors.append(transform(image.convert("RGB")))
                batch_items.append(item)
            except Exception as error:
                print(f"error: {item['path']} | {error}")

        if not batch_tensors:
            continue

        with torch.no_grad():
            features = model(torch.stack(batch_tensors).to(device))
            # normalize, so the inner product is the cosine similarity
            features = torch.nn.functional.normalize(features, p=2, dim=1)

        embeddings.extend(features.cpu().numpy())
        valid_images.extend(batch_items)

    np.save(EMBEDDINGS_FILE, np.array(embeddings, dtype=np.float32))
    pd.DataFrame(valid_images).to_csv(IMAGES_CSV, index=False)

    print(f"images processed: {len(valid_images)}")
    print(f"embeddings saved in: {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()