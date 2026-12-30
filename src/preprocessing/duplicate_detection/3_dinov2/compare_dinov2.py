import shutil
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
EMBEDDINGS_FILE = OUTPUT_DIR / "dinov2_embeddings.npy"
IMAGES_CSV = OUTPUT_DIR / "dinov2_images.csv"
DUPLICATES_CSV = OUTPUT_DIR / "dinov2_duplicates.csv"
PREVIEW_DIR = OUTPUT_DIR / "dinov2_duplicates"

# two photos are a candidate pair if their cosine similarity is this value or more
SIMILARITY_THRESHOLD = 0.95

# number of nearest photos to check for each photo
TOP_K = 50


def main():
    embeddings = np.load(EMBEDDINGS_FILE)
    df = pd.read_csv(IMAGES_CSV)

    if len(embeddings) != len(df):
        raise ValueError("embeddings and image csv do not match")

    # remove the photos that were moved, so they are not compared again
    exists = df["path"].apply(lambda path: (REPO_ROOT / path).is_file()).to_numpy()
    embeddings = embeddings[exists]
    df = df[exists].reset_index(drop=True)

    print(f"total images: {len(df)}")

    # load old is_similar values, so they are not lost when the script runs again
    old_labels = {}
    if DUPLICATES_CSV.exists():
        old_df = pd.read_csv(DUPLICATES_CSV)
        old_labels = {
            (row["image_1"], row["image_2"]): row["is_similar"]
            for _, row in old_df.iterrows()
        }

    embeddings = np.ascontiguousarray(embeddings.astype(np.float32))

    # HNSW index for fast nearest neighbor search
    index = faiss.IndexHNSWFlat(embeddings.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = 128

    print("building index...")
    index.add(embeddings)

    print("searching similar images...")
    similarities, neighbors = index.search(embeddings, TOP_K + 1)

    # key = (i, j) with i < j, value = best similarity of the pair
    pairs = {}
    for i in tqdm(range(len(embeddings)), desc="collecting pairs"):
        for similarity, j in zip(similarities[i], neighbors[i]):
            # skip empty results and the photo itself
            if j < 0 or i == j:
                continue
            if similarity < SIMILARITY_THRESHOLD:
                continue
            key = tuple(sorted((i, int(j))))
            pairs[key] = max(pairs.get(key, 0), float(similarity))

    candidates = []
    for (i, j), similarity in pairs.items():
        image_1 = df.loc[i, "path"]
        image_2 = df.loc[j, "path"]
        candidates.append({
            "image_1": image_1,
            "image_2": image_2,
            "dataset_1": df.loc[i, "dataset"],
            "dataset_2": df.loc[j, "dataset"],
            "cosine_similarity": round(similarity, 5),
            "is_similar": old_labels.get((image_1, image_2), 1)
        })

    result = pd.DataFrame(candidates)
    if not result.empty:
        result = result.sort_values("cosine_similarity", ascending=False, kind="stable").reset_index(drop=True)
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

    print(f"candidate pairs: {len(result)}")
    print(f"similarity threshold: {SIMILARITY_THRESHOLD}")


if __name__ == "__main__":
    main()