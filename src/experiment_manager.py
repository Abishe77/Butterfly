import json
from pathlib import Path

REGISTRY_PATH = Path("artifacts/experiments/registry.json")


def generate_experiment_id():
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)

    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
            registry = json.load(file)

        last_id = registry["last_experiment_id"]

    else:
        last_id = 0

    new_id = last_id + 1

    registry = {
        "last_experiment_id": new_id
    }

    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    return new_id