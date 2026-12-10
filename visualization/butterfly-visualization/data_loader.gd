
extends Node3D

class_name ButterflyData

var ground_truth = []
var gappy_pod = []
var neural_network = []

var sensor_indices = []

var grid_shape = []
var grid_spacing = 0.0
var time_step = 0.0


func _ready():

	# locating the exported reconstruction
	var file = FileAccess.open(
		"res://data/reconstruction.json",
		FileAccess.READ
	)

	if file == null:
		push_error("Could not open reconstruction data.")
		return

	# reading the json data
	var json_text = file.get_as_text()
	var data = JSON.parse_string(json_text)

	if data == null:
		push_error("Could not parse reconstruction data.")
		return

	# extracting the metadata
	grid_shape = data["grid_shape"]
	grid_spacing = data["grid_spacing"]
	time_step = data["time_step"]

	# extracting the reconstructed velocity fields
	ground_truth = data["ground_truth"]
	gappy_pod = data["gappy_pod"]
	neural_network = data["neural_network"]

	# extracting sensor positions
	sensor_indices = data["sensor_indices"]

	print("Reconstruction data loaded!")
	print("Grid shape: ", grid_shape)
	print("Grid spacing: ", grid_spacing)
	print("Time step: ", time_step)

	print("Ground truth depth: ", ground_truth.size())
	print("Gappy POD depth: ", gappy_pod.size())
	print("Neural network depth: ", neural_network.size())

	print("Sensor count: ", sensor_indices.size())
