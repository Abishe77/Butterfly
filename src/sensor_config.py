from enum import Enum
import json
from pathlib import Path


def create_sensor_config(name,count, strategy, seed):
    config = {
        "experiment_name" : name,
        "count": count,
        #checks if smth is ENum if enum converts them to str , if already str just stores it
        "strategy": strategy.value if isinstance(strategy,Enum) else strategy,
        "seed": seed
    }

    return config

def save_sensor_config(config):
    config_path = Path("artifacts/session/sensor_config.json")

    config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)