# Realtime Face Mask Detection

Classifies face crops into 3 classes: with_mask, without_mask, incorrect_mask.
The same model is trained on 3 versions of the data and the results are compared:

1. Level 1: baseline (real crops only)
2. Level 2: level 1 + augmented images in train set
3. Level 3: level 2 + photos with fake(photoshopped) masks

## Datasets

Download them and put them in data/raw/ (see data/README.md).

- dataset_1: andrewmvd, Face Mask Detection (https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
- dataset_2: Covid Face-Mask Monitoring Dataset (https://www.kaggle.com/datasets/jishan900/covid-facemask-monitoring-dataset)
- dataset_3: MAFA (https://www.kaggle.com/datasets/rahulmangalampalli/mafa-data)
- dataset_4: Medical mask (https://humansintheloop.org/medical-mask-dataset/)

## Pipeline order

1. src/preprocessing/duplicate_detection/  (1_sha256, 2_phash, 3_dinov2)
2. src/preprocessing/face_cropping/        (one script per dataset)
3. src/preprocessing/combine_and_rename.py
4. src/preprocessing/split_dataset.py
5. src/training/train.py

## Setup

pip install -r requirements.txt
