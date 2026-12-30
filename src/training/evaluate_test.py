import json

import numpy as np
import torch
import train


def mean_std(values):
    """Mean and sample std (ddof=1). Std is nan for one seed."""
    std = np.std(values, ddof=1) if len(values) > 1 else float("nan")
    return np.mean(values), std


def check_run(model_name, seed):
    """True only if the run is finished and its files are correct."""
    run_name = f"{model_name}_seed{seed}"
    model_dir = train.MODELS_DIR / run_name
    result_dir = train.RESULTS_DIR / run_name

    if not (result_dir / "val_results.json").exists():
        print(f"{run_name}: training is not finished, skipped")
        return False

    if not (model_dir / "best.pt").exists():
        print(f"{run_name}: best.pt not found, skipped")
        return False

    if not (result_dir / "config.json").exists():
        print(f"{run_name}: config.json not found, skipped")
        return False

    # stop if current settings differ from the trained run
    with open(result_dir / "config.json") as file:
        saved = json.load(file)
    differences = train.find_differences(saved, train.get_settings(model_name, seed))
    if differences:
        raise ValueError(f"{run_name}: settings are different from the trained run: {differences}")

    return True


def test_one_run(model_name, seed, test_images, test_labels):
    """Load a saved test result, or make it from the best model."""
    run_name = f"{model_name}_seed{seed}"
    test_file = train.RESULTS_DIR / run_name / "test_results.json"

    # the test result is saved once and never made again
    if test_file.exists():
        print(f"{run_name}: test result already exists, loaded")
        with open(test_file) as file:
            return json.load(file)

    # no pretrained weights: trained weights come from best.pt
    model = train.create_model(model_name, pretrained=False).to(train.DEVICE)
    model.load_state_dict(torch.load(train.MODELS_DIR / run_name / "best.pt", map_location=train.DEVICE))
    mean, std = train.get_mean_std(model)

    predictions = train.predict(model, test_images, mean, std)
    metrics = train.calculate_metrics(test_labels, predictions)

    with open(test_file, "w") as file:
        json.dump(metrics, file, indent=2)

    print(f"{run_name}: test macro F1 {metrics['macro_f1']:.4f}")
    return metrics


def main():
    """Check runs, test them, print mean and sample std."""
    print(f"level: {train.LEVEL}")

    # models and seeds come from the config file of the level
    model_names = train.config["models"]
    seeds = train.config["seeds"]

    # test set is only for the final model: config must list one model
    if len(model_names) != 1:
        raise ValueError(
            f"the config has {len(model_names)} models. "
            f"Keep only the chosen model in config/{train.LEVEL}.yaml before the final test."
        )

    # check all runs first; load test images only if a run is ready
    ready_runs = {}
    for model_name in model_names:
        ready_runs[model_name] = [seed for seed in seeds if check_run(model_name, seed)]

    if not any(ready_runs.values()):
        print("\nno finished runs found, nothing to test")
        return

    test_images, test_labels = train.load_split("test")

    print("\nresults on the test set (mean and sample std over seeds):")

    for model_name, ready_seeds in ready_runs.items():
        if not ready_seeds:
            print(f"{model_name}: no finished runs")
            continue

        f1_values = []
        recall_values = []
        precision_values = []

        for seed in ready_seeds:
            metrics = test_one_run(model_name, seed, test_images, test_labels)
            f1_values.append(metrics["macro_f1"])
            recall_values.append(metrics["per_class"]["incorrect_mask"]["recall"])
            precision_values.append(metrics["per_class"]["incorrect_mask"]["precision"])

        f1_mean, f1_std = mean_std(f1_values)
        recall_mean, recall_std = mean_std(recall_values)
        precision_mean, precision_std = mean_std(precision_values)

        print(
            f"{model_name} ({len(ready_seeds)} seeds, sample std): "
            f"macro F1 {f1_mean:.4f} +- {f1_std:.4f}, "
            f"incorrect_mask recall {recall_mean:.4f} +- {recall_std:.4f}, "
            f"incorrect_mask precision {precision_mean:.4f} +- {precision_std:.4f}"
        )

        if len(ready_seeds) < len(seeds):
            print(f"WARNING: only {len(ready_seeds)} of {len(seeds)} seeds are finished for {model_name}")


if __name__ == "__main__":
    main()
