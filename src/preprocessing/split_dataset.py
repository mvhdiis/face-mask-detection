import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
COMBINED_DIR = REPO_ROOT / "data" / "combined"
OUTPUT_DIR = REPO_ROOT / "data" / "splits" / "level1_baseline"

CLASSES = ["with_mask", "without_mask", "incorrect_mask"]

SEED = 42

# 1 / 7 = about 14% of the data goes to test
TEST_FOLDS = 7

# 1 / 6 of the rest = about 14% of the data goes to val
VAL_FOLDS = 6


def take_one_fold(df, n_splits):
    # returns (rest, one_fold), the groups are never split between them
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rest_index, fold_index = next(splitter.split(df, df["class"], df["group"]))
    return df.iloc[rest_index], df.iloc[fold_index]


def main():
    df = pd.read_csv(COMBINED_DIR / "metadata.csv")

    # crops of the same photo have the same group
    # the dataset name is in the group, because two datasets can have the same photo name
    df["group"] = df["dataset"] + "_" + df["source_photo"].astype(str)

    train_val, test = take_one_fold(df, TEST_FOLDS)
    train, val = take_one_fold(train_val, VAL_FOLDS)

    train = train.assign(split="train")
    val = val.assign(split="val")
    test = test.assign(split="test")

    # a photo must be in only one split
    assert not set(train["group"]) & set(val["group"])
    assert not set(train["group"]) & set(test["group"])
    assert not set(val["group"]) & set(test["group"])

    result = pd.concat([train, val, test]).sort_values("new_name").reset_index(drop=True)

    for split in ["train", "val", "test"]:
        for class_name in CLASSES:
            (OUTPUT_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

    for _, row in tqdm(result.iterrows(), total=len(result), desc="copying images"):
        source = COMBINED_DIR / row["class"] / row["new_name"]
        destination = OUTPUT_DIR / row["split"] / row["class"] / row["new_name"]
        shutil.copy2(source, destination)

    # this file is used again in level 2 and level 3, so val and test stay the same
    result.to_csv(OUTPUT_DIR / "split.csv", index=False)

    counts = result.groupby(["split", "class"]).size().unstack(fill_value=0)
    counts = counts.loc[["train", "val", "test"], CLASSES]
    print("\nimages per split:")
    print(counts)

    print("\npercent of each class in each split:")
    print((counts / counts.sum() * 100).round(1))

    print("\npercent of all images in each split:")
    print((result["split"].value_counts(normalize=True) * 100).round(1))


if __name__ == "__main__":
    main()