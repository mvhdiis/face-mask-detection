import shutil
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = REPO_ROOT / "data" / "raw"
REMOVED_DIR = REPO_ROOT / "data" / "removed_duplicates" / "dinov2"

DUPLICATES_CSV = Path(__file__).resolve().parent / "output" / "dinov2_duplicates.csv"

# set to True to really move the photos
MOVE = True


def main():
    df = pd.read_csv(DUPLICATES_CSV)

    # skip the pairs that are not real duplicates (is_similar = 0)
    df = df[df["is_similar"] == 1]

    total_moved = 0
    total_skipped = 0

    for _, row in df.iterrows():
        image_1 = REPO_ROOT / row["image_1"]
        image_2 = REPO_ROOT / row["image_2"]

        # skip the pair if one of the photos is already moved
        if not image_1.is_file() or not image_2.is_file():
            print(f"skipped: {image_1} | {image_2}")
            total_skipped += 1
            continue

        # keep image_1, move image_2
        if MOVE:
            destination = REMOVED_DIR / image_2.relative_to(RAW_DIR)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(image_2), str(destination))
        else:
            print(f"would move: {image_2}")

        total_moved += 1

    print(f"photos {'moved' if MOVE else 'to move'}: {total_moved}")
    print(f"pairs skipped: {total_skipped}")


if __name__ == "__main__":
    main()