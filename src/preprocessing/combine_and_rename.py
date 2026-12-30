import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
CROPPED_DIR = REPO_ROOT / "data" / "cropped"
COMBINED_DIR = REPO_ROOT / "data" / "combined"

DATASETS = ["dataset_1", "dataset_2", "dataset_3", "dataset_4"]
CLASSES = ["with_mask", "without_mask", "incorrect_mask"]


def main():
    for class_name in CLASSES:
        (COMBINED_DIR / class_name).mkdir(parents=True, exist_ok=True)

    records = []

    for dataset in DATASETS:
        dataset_number = dataset.split("_")[1]

        for class_name in CLASSES:
            folder = CROPPED_DIR / dataset / class_name
            if not folder.exists():
                print(f"folder not found: {folder}")
                continue

            # sorted, so the new names are always the same
            files = sorted(folder.glob("*.png"))

            for counter, path in enumerate(tqdm(files, desc=f"{dataset} {class_name}"), start=1):
                new_name = f"ds{dataset_number}_{class_name}_{counter:06d}.png"
                shutil.copy2(path, COMBINED_DIR / class_name / new_name)

                # the crop name is <photo name>_<face number>, so we remove the face number
                source_photo = path.stem.rsplit("_", 1)[0]

                records.append({
                    "new_name": new_name,
                    "class": class_name,
                    "dataset": dataset,
                    "source_photo": source_photo,
                    "original_filename": path.name
                })

    df = pd.DataFrame(records)
    df.to_csv(COMBINED_DIR / "metadata.csv", index=False)

    print(f"total images: {len(df)}")
    print(df.groupby(["dataset", "class"]).size().unstack(fill_value=0))
    print(df["class"].value_counts())


if __name__ == "__main__":
    main()