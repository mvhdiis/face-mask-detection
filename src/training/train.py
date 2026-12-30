import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import timm
import torch
import yaml
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]

LEVEL = os.environ.get("LEVEL", "level1")

# read the settings for this level
with open(Path(__file__).resolve().parent / "config" / f"{LEVEL}.yaml") as file:
    config = yaml.safe_load(file)

OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", REPO_ROOT))
DATA_DIR = REPO_ROOT / "data" / "splits" / config["data_folder"]
MODELS_DIR = OUTPUT_ROOT / "models" / LEVEL
RESULTS_DIR = OUTPUT_ROOT / "experiments" / LEVEL

CLASSES = ["incorrect_mask", "with_mask", "without_mask"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
IMAGE_SIZE = config["image_size"]

# AMP = mixed precision, for faster GPU training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def set_seed(seed):
    """Make random choices repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_atomic(data, path):
    """Save via a temp file, so a stop during saving keeps the old file."""
    temp_path = path.with_name(path.name + ".tmp")
    torch.save(data, temp_path)
    os.replace(temp_path, path)


def load_split(split):
    """Read one split into memory. Folder name = class."""
    paths = []
    labels = []
    for label, class_name in enumerate(CLASSES):
        # sorted = same image order in every run
        class_paths = [
            path for path in sorted((DATA_DIR / split / class_name).glob("*"))
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        # stop early if a class folder is missing or empty
        if not class_paths:
            raise FileNotFoundError(f"no images found in {DATA_DIR / split / class_name}")
        paths.extend(class_paths)
        labels.extend([label] * len(class_paths))

    images = np.empty((len(paths), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    def load_one(i):
        with Image.open(paths[i]) as image:
            image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            images[i] = np.asarray(image)

    # threads read many small files at the same time
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(tqdm(executor.map(load_one, range(len(paths))), total=len(paths), desc=f"loading {split}"))

    labels = np.array(labels, dtype=np.int64)
    print(f"{split}: {len(labels)} images, per class {CLASSES}: {np.bincount(labels).tolist()}")
    return images, labels


def create_model(model_name, pretrained):
    """Create a timm model with 3 outputs."""
    return timm.create_model(model_name, pretrained=pretrained, num_classes=len(CLASSES))


def get_mean_std(model):
    """Normalization values of the pretrained model, scaled to 0-255."""
    data_config = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(data_config["mean"], device=DEVICE).view(1, 3, 1, 1) * 255
    std = torch.tensor(data_config["std"], device=DEVICE).view(1, 3, 1, 1) * 255
    return mean, std


def get_settings(model_name, seed):
    """Settings of one run. Model/seed lists are not included."""
    settings = {k: v for k, v in config.items() if k not in ["models", "seeds"]}
    settings["classes"] = CLASSES
    settings["model"] = model_name
    settings["seed"] = seed
    return settings


def find_differences(saved, current):
    """Names of settings that are not the same in both dicts."""
    keys = set(saved) | set(current)
    return sorted(key for key in keys if saved.get(key) != current.get(key))


def check_settings(settings, model_dir, result_dir):
    """Save run settings once. Stop if settings change later."""
    settings_file = result_dir / "config.json"

    if settings_file.exists():
        with open(settings_file) as file:
            saved = json.load(file)
        differences = find_differences(saved, settings)
        if differences:
            raise ValueError(
                f"settings changed since this run started: {differences}. "
                f"Delete the folders {model_dir} and {result_dir} to start a new run."
            )
        return

    # config.json next to the model and next to the results
    for folder in [model_dir, result_dir]:
        with open(folder / "config.json", "w") as file:
            json.dump(settings, file, indent=2)


def prepare_batch(images, indexes, mean, std):
    """uint8 (N, H, W, 3) -> normalized float (N, 3, H, W) on DEVICE."""
    batch = torch.from_numpy(images[indexes]).to(DEVICE)
    batch = batch.permute(0, 3, 1, 2).float()
    return (batch - mean) / std


def predict(model, images, mean, std):
    """Predict the class of every image. No training here."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(images), 256):
            indexes = np.arange(start, min(start + 256, len(images)))
            batch = prepare_batch(images, indexes, mean, std)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                outputs = model(batch)
            # highest score = prediction
            predictions.append(outputs.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def calculate_metrics(labels, predictions):
    """Accuracy, macro F1, per-class scores, confusion matrix."""
    class_ids = list(range(len(CLASSES)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, zero_division=0
    )
    per_class = {}
    for i, name in enumerate(CLASSES):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i])
        }
    return {
        "accuracy": float((labels == predictions).mean()),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=class_ids).tolist()
    }


def measure_latency(model, device):
    """Mean time for one image in ms. Classifier only, no face detector."""
    model = model.to(device).eval()
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    runs = 100
    with torch.no_grad():
        # warmup runs, not measured
        for _ in range(10):
            model(image)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(image)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000


def train_model(model_name, seed, train_data, val_data, model_dir, result_dir):
    """Train one run. Save the epoch with the best val macro F1."""
    set_seed(seed)
    train_images, train_labels = train_data
    val_images, val_labels = val_data

    epochs = config["epochs"]
    warmup_epochs = config["warmup_epochs"]
    batch_size = config["batch_size"]

    # start from ImageNet weights; only the last layer is new
    model = create_model(model_name, pretrained=True).to(DEVICE)
    mean, std = get_mean_std(model)

    # fixed class weights from the config file, same in all levels
    weights = torch.tensor(config["class_weights"], dtype=torch.float32, device=DEVICE)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )

    # warmup: learning rate grows first, then follows a cosine curve
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )

    # scaler for mixed-precision training
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    start_epoch = 0
    best_f1 = 0.0
    best_epoch = 0
    best_metrics = None
    history = []

    # continue from the last checkpoint if the run was stopped
    last_file = model_dir / "last.pt"
    if last_file.exists():
        # weights_only=False: safe only for trusted checkpoint files
        checkpoint = torch.load(last_file, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        best_epoch = checkpoint["best_epoch"]
        best_metrics = checkpoint["best_metrics"]
        history = checkpoint["history"]
        print(f"continue from epoch {start_epoch + 1}")

    for epoch in range(start_epoch, epochs):
        start_time = time.time()
        model.train()

        # the batch order depends on the seed and the epoch
        order = np.random.default_rng([seed, epoch]).permutation(len(train_labels))
        total_loss = 0.0

        for start in tqdm(range(0, len(order), batch_size), desc=f"epoch {epoch + 1}/{epochs}", leave=False):
            indexes = order[start:start + batch_size]
            batch = prepare_batch(train_images, indexes, mean, std)
            targets = torch.from_numpy(train_labels[indexes]).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                outputs = model(batch)
            # loss in float32, outside mixed precision, for stability
            loss = criterion(outputs.float(), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # weight by batch size: the last batch can be smaller
            total_loss += loss.item() * len(indexes)

        scheduler.step()

        # val check after each epoch
        metrics = calculate_metrics(val_labels, predict(model, val_images, mean, std))
        recall = metrics["per_class"]["incorrect_mask"]["recall"]
        precision = metrics["per_class"]["incorrect_mask"]["precision"]

        history.append({
            "epoch": epoch + 1,
            "train_loss": total_loss / len(order),
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_incorrect_mask_recall": recall,
            "val_incorrect_mask_precision": precision
        })

        # the best epoch is the one with the highest macro F1 on the val set
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch + 1
            best_metrics = metrics
            save_atomic(model.state_dict(), model_dir / "best.pt")

        save_atomic({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "history": history
        }, last_file)

        print(
            f"epoch {epoch + 1}/{epochs} | train loss {history[-1]['train_loss']:.4f} | "
            f"val macro F1 {metrics['macro_f1']:.4f} | "
            f"incorrect_mask recall {recall:.4f} precision {precision:.4f} | "
            f"{time.time() - start_time:.0f}s"
        )

    # load the best model, then measure its size and speed
    model.load_state_dict(torch.load(model_dir / "best.pt", map_location=DEVICE))
    gpu_latency = None
    if DEVICE.type == "cuda":
        gpu_latency = round(measure_latency(model, DEVICE), 2)
    cpu_latency = round(measure_latency(model, torch.device("cpu")), 2)

    # camera code needs the same normalization as training
    data_config = timm.data.resolve_data_config({}, model=model)

    results = {
        "model": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_metrics": best_metrics,
        "parameters_million": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "gpu_latency_ms": gpu_latency,
        "cpu_latency_ms": cpu_latency,
        "image_size": IMAGE_SIZE,
        "mean": list(data_config["mean"]),
        "std": list(data_config["std"]),
        "history": history
    }
    with open(result_dir / "val_results.json", "w") as file:
        json.dump(results, file, indent=2)

    # the run is finished, so the big checkpoint is not needed anymore
    last_file.unlink()


def run(model_name, seed, train_data, val_data):
    """One model + one seed. Skip the run if it is already done."""
    run_name = f"{model_name}_seed{seed}"
    model_dir = MODELS_DIR / run_name
    result_dir = RESULTS_DIR / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {run_name} ===")

    # stop if the settings are not the same as when this run was started
    check_settings(get_settings(model_name, seed), model_dir, result_dir)

    # a run is finished when its val results file exists
    if (result_dir / "val_results.json").exists():
        print("training already finished, skipped")
    else:
        train_model(model_name, seed, train_data, val_data, model_dir, result_dir)


def print_summary():
    """Print one result line per run."""
    print("\nresults on the val set:")
    for file in sorted(RESULTS_DIR.glob("*/val_results.json")):
        with open(file) as f:
            r = json.load(f)
        incorrect = r["val_metrics"]["per_class"]["incorrect_mask"]
        print(
            f"{r['model']} seed {r['seed']}: best epoch {r['best_epoch']}, "
            f"macro F1 {r['val_metrics']['macro_f1']:.4f}, "
            f"incorrect_mask recall {incorrect['recall']:.4f} precision {incorrect['precision']:.4f}, "
            f"{r['parameters_million']}M params, gpu {r['gpu_latency_ms']} ms, cpu {r['cpu_latency_ms']} ms"
        )


def main():
    """Load data once, train all runs, print a summary."""
    print(f"device: {DEVICE}")
    print(f"level: {LEVEL}")

    # all runs share the same loaded data
    train_data = load_split("train")
    val_data = load_split("val")

    for model_name in config["models"]:
        for seed in config["seeds"]:
            run(model_name, seed, train_data, val_data)

    print_summary()


if __name__ == "__main__":
    main()