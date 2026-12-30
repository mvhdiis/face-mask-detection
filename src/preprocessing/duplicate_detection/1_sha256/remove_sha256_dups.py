import shutil
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]

RAW_DIR = REPO_ROOT / "data" / "raw"
REMOVED_DIR = REPO_ROOT / "data" / "removed_duplicates" / "sha256"

DUPLICATES_CSV = Path(__file__).resolve().parent / "output" / "sha256_duplicates.csv"

# set to True to really move the photos
MOVE = False


def main():
    df = pd.read_csv(DUPLICATES_CSV)

    # skip the groups that are not real duplicates (is_similar = 0)
    df = df[df["is_similar"] == 1]

    total = 0

    for paths in df["paths"]:
        # keep the first photo, move the others
        for image_path in paths.split(" | ")[1:]:
            path = REPO_ROOT / image_path

            if not path.exists():
                print(f"file not found: {path}")
                continue

            if MOVE:
                destination = REMOVED_DIR / path.relative_to(RAW_DIR)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(destination))
            else:
                print(f"would move: {path}")

            total += 1

    print(f"photos {'moved' if MOVE else 'to move'}: {total}")


if __name__ == "__main__":
    main()