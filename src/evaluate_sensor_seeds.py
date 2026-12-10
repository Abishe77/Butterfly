
import json
import torch

from src import evaluate_nn as evaluation


# Sensor layouts to evaluate
SEEDS = [42, 456, 789, 2026]

SENSOR_COUNTS = evaluation.SENSOR_COUNTS

BASELINE_COMPARISON = (
    evaluation.RESULTS_DIR
    / "sensor_count_gradient_comparison.json"
)

BASELINE_SNAPSHOTS = (
    evaluation.RESULTS_DIR
    / "sensor_count_gradient_per_snapshot_metrics.json"
)


def load_baseline_results():

    print("Loading existing seed-123 results...")

    with open(BASELINE_COMPARISON, "r") as file:
        comparison = json.load(file)

    with open(BASELINE_SNAPSHOTS, "r") as file:
        per_snapshot = json.load(file)

    return comparison, per_snapshot


def evaluate_seed(
    seed,
    model,
    velocity_mean,
    velocity_std,
    pod,
    X_test,
    device
):

    print(f"\n{'=' * 55}")
    print(f"Starting sensor-layout experiment: Seed {seed}")
    print(f"{'=' * 55}")

    sensor_layouts = evaluation.generate_nested_sensor_layouts(seed)

    all_results = {}
    all_per_snapshot_results = {}

    total_snapshots = X_test.shape[1]

    for n_sensors in SENSOR_COUNTS:

        print(f"\nEvaluating {n_sensors} sensors | Seed {seed}")

        sensor_indices = sensor_layouts[n_sensors]

        test_loader = evaluation.prepare_test_loader(
            X_test,
            velocity_mean,
            velocity_std,
            sensor_indices
        )

        neural_records = []
        pod_records = []

        snapshot_number = 0

        for batch_number, batch in enumerate(test_loader):

            sensor_input, target, batch_sensor_indices = batch

            (
                original,
                neural_prediction,
                pod_prediction,
                indices
            ) = evaluation.reconstruct_batch(
                model,
                pod,
                sensor_input,
                target,
                batch_sensor_indices,
                velocity_mean,
                velocity_std,
                device
            )

            for i in range(len(original)):

                neural_metrics = evaluation.evaluate_snapshot(
                    original[i],
                    neural_prediction[i],
                    indices[i]
                )

                pod_metrics = evaluation.evaluate_snapshot(
                    original[i],
                    pod_prediction[i],
                    indices[i]
                )

                neural_records.append(neural_metrics)
                pod_records.append(pod_metrics)

                snapshot_number += 1

            if (batch_number + 1) % 100 == 0:

                print(
                    f"Progress: {snapshot_number}/"
                    f"{total_snapshots} snapshots"
                )

        configuration_results = {
            "experiment": {
                "case": evaluation.CASE_NAME,
                "test_snapshots": snapshot_number,
                "sensor_count": n_sensors,
                "pod_modes": pod.n_modes,
                "pod_regularization": pod.regularization,
                "sensor_seed": seed,
                "sensor_layout": "nested",
                "sensor_indices": sensor_indices.tolist()
            },

            "neural": evaluation.aggregate_metric_records(
                neural_records
            ),

            "gappy_pod": evaluation.aggregate_metric_records(
                pod_records
            )
        }

        all_results[str(n_sensors)] = configuration_results

        all_per_snapshot_results[str(n_sensors)] = {
            "neural": neural_records,
            "gappy_pod": pod_records
        }

        print(f"\nCompleted {n_sensors} sensors")

        print(
            f"Neural RMSE: "
            f"{configuration_results['neural']['overall']['rmse']['mean']:.6f}"
        )

        print(
            f"Gappy POD RMSE: "
            f"{configuration_results['gappy_pod']['overall']['rmse']['mean']:.6f}"
        )

    # Save this seed's results independently
    evaluation.RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison_file = (
        evaluation.RESULTS_DIR
        / f"sensor_seed_{seed}_comparison.json"
    )

    snapshot_file = (
        evaluation.RESULTS_DIR
        / f"sensor_seed_{seed}_per_snapshot_metrics.json"
    )

    evaluation.save_metrics(
        {
            "experiment": {
                "name": "sensor_layout_robustness",
                "case": evaluation.CASE_NAME,
                "sensor_counts": SENSOR_COUNTS,
                "test_snapshots": total_snapshots,
                "sensor_seed": seed,
                "sensor_layout": "nested"
            },
            "configurations": all_results
        },
        comparison_file
    )

    evaluation.save_metrics(
        all_per_snapshot_results,
        snapshot_file
    )

    print(f"\nSeed {seed} completed!")
    print(f"Aggregate results: {comparison_file}")
    print(f"Per-snapshot results: {snapshot_file}")

    return all_results, all_per_snapshot_results


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Reuse existing seed-123 results
    baseline_comparison, baseline_snapshots = (
        load_baseline_results()
    )

    # Load models and test data only once
    print("\nLoading models...")
    model, velocity_mean, velocity_std, pod = (
        evaluation.load_models(device)
    )

    print("\nLoading test dataset...")
    X_test = evaluation.load_test_data()

    # Evaluate the four new sensor layouts
    for seed in SEEDS:

        evaluate_seed(
            seed,
            model,
            velocity_mean,
            velocity_std,
            pod,
            X_test,
            device
        )

    print("\nAll new sensor-layout experiments completed!")
    print("Seed 123 results were reused, not recomputed.")


if __name__ == "__main__":
    main()
