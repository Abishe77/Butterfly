
import json
from pathlib import Path
from data_loader import load_snapshot

# loading the first experimental snapshot
velocity = load_snapshot(1)

# preparing the exported data
data = {
    "grid_shape": [15, 15, 15],
    "grid_spacing": 0.001,
    "time_step": 0.005,
    "velocity": velocity.tolist()
}

# saving the data inside the Godot project
output_path = (
    Path(__file__).resolve().parent.parent
    / "visualization"
    / "data"
    / "snapshot.json"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as file:
    json.dump(data, file)

print("Experimental snapshot exported!")
print("Velocity shape:", velocity.shape)
print("Saved to:", output_path)
