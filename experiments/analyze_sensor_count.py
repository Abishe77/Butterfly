
import json
import statistics
from pathlib import Path

RESULTS_DIR = Path("results/neural")

SEEDS = [123, 42, 456, 789, 2026]
SENSOR_COUNTS = [20, 50, 100, 200, 500]
METHODS = ["neural", "gappy_pod"]
REGIONS = ["overall", "unobserved"]


def load_results():
    results = {}

    for seed in SEEDS:
        path = RESULTS_DIR / f"sensor_seed_{seed}_comparison.json"

        with path.open("r") as file:
            data = json.load(file)

        if data["experiment"]["sensor_seed"] != seed:
            raise ValueError(f"Unexpected seed in {path}")

        if data["experiment"]["test_snapshots"] != 3594:
            raise ValueError(f"Unexpected snapshot count in {path}")

        results[seed] = data

    return results


def mean_std(values):
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
    }


def main():
    results = load_results()
    summary = {}

    for count in SENSOR_COUNTS:
        count_key = str(count)
        summary[count_key] = {}

        for method in METHODS:
            summary[count_key][method] = {}

            for region in REGIONS:
                # One mean RMSE per seed.
                seed_values = [
                    results[seed]["configurations"][count_key]
                    [method][region]["rmse"]["mean"]
                    for seed in SEEDS
                ]

                summary[count_key][method][region] = {
                    **mean_std(seed_values),
                    "per_seed": dict(zip(SEEDS, seed_values)),
                }

        # Paired improvement: compare methods within each seed.
        improvements = []

        for seed in SEEDS:
            neural = results[seed]["configurations"][count_key]
            pod = neural["gappy_pod"]

            neural_rmse = neural["neural"]["unobserved"]["rmse"]["mean"]
            pod_rmse = pod["unobserved"]["rmse"]["mean"]

            improvement = (pod_rmse - neural_rmse) / pod_rmse * 100
            improvements.append(improvement)

        summary[count_key]["neural_improvement_over_pod_percent"] = {
            **mean_std(improvements),
            "per_seed": dict(zip(SEEDS, improvements)),
        }

    output_path = RESULTS_DIR / "sensor_count_seed_aggregate.json"

    with output_path.open("w") as file:
        json.dump(summary, file, indent=2)

    print("\nFIVE-SEED SENSOR COUNT ANALYSIS")
    print("Values are mean ± sample standard deviation across seeds.\n")

    print(
        f"{'Sensors':>8} | {'Method':<10} | "
        f"{'Overall RMSE':>22} | {'Unobserved RMSE':>22}"
    )
    print("-" * 75)

    for count in SENSOR_COUNTS:
        entry = summary[str(count)]

        for method in METHODS:
            overall = entry[method]["overall"]
            unobserved = entry[method]["unobserved"]

            print(
                f"{count:>8} | {method:<10} | "
                f"{overall['mean']:.6f} ± {overall['std']:.6f} | "
                f"{unobserved['mean']:.6f} ± {unobserved['std']:.6f}"
            )

        improvement = entry["neural_improvement_over_pod_percent"]
        print(
            f"         Neural improvement on unobserved field: "
            f"{improvement['mean']:.2f}% ± {improvement['std']:.2f}%\n"
        )

    print(f"Saved aggregate results to: {output_path}")


if __name__ == "__main__":
    main()
