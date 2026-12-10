
extends Node3D

@onready var particle_renderer = $MultiMeshInstance3D

var velocity_field = []
var particle_positions = []

var particle_count = 100
var particle_mesh: MultiMesh

var grid_size = 15
var world_size = 3.0
var grid_spacing = 0.001
var time_step = 0.005
var playback_speed = 0.05


func _ready():

	# waiting for the root data loader
	await get_tree().process_frame

	var data_loader = get_node("/root/Butterfly")

	velocity_field = data_loader.gappy_pod
	grid_spacing = data_loader.grid_spacing
	time_step = data_loader.time_step

	if velocity_field.is_empty():
		push_error("Gappy POD velocity field is empty.")
		return

	# creating the multimesh
	particle_mesh = MultiMesh.new()
	particle_mesh.transform_format = MultiMesh.TRANSFORM_3D

	# creating the particle shape
	var sphere = SphereMesh.new()
	sphere.radius = 0.035
	sphere.height = 0.07

	# creating the particle material
	var material = StandardMaterial3D.new()
	material.albedo_color = Color("#00D9FF")
	material.emission_enabled = true
	material.emission = Color("#00D9FF")
	material.emission_energy_multiplier = 0.5

	sphere.material = material

	particle_mesh.mesh = sphere
	particle_mesh.instance_count = particle_count

	# assigning the multimesh to the renderer
	particle_renderer.multimesh = particle_mesh

	# injecting particles into the volume
	for i in range(particle_count):

		var position = spawn_particle()

		particle_positions.append(position)

		particle_mesh.set_instance_transform(
			i,
			Transform3D(Basis(), position)
		)

	print("Particle renderer initialized!")
	print("Particle count: ", particle_count)
	print("Gappy POD velocity field connected!")

	# checking velocity near the inlet
	for i in range(5):
		print(
			"Inlet velocity: ",
			get_velocity(Vector3(-1.5, -1.5 + i * 0.75, 0.0))
		)


func spawn_particle() -> Vector3:

	# placing particles near the inlet
	return Vector3(
		-1.5,
		randf_range(-1.5, 1.5),
		randf_range(-1.5, 1.5)
	)


func grid_velocity(z: int, x: int, y: int) -> Vector3:

	# reading velocity components from the grid
	var velocity = velocity_field[z][x][y]

	return Vector3(
		velocity[0],
		velocity[1],
		velocity[2]
	)


func get_velocity(position: Vector3) -> Vector3:

	# converting world position to continuous grid coordinates
	var grid_x = (position.x + 1.5) / (world_size / 14.0)
	var grid_y = (position.y + 1.5) / (world_size / 14.0)
	var grid_z = (position.z + 1.5) / (world_size / 14.0)

	# finding the lower grid coordinates
	var x0 = clampi(int(floor(grid_x)), 0, grid_size - 2)
	var y0 = clampi(int(floor(grid_y)), 0, grid_size - 2)
	var z0 = clampi(int(floor(grid_z)), 0, grid_size - 2)

	# finding the upper grid coordinates
	var x1 = x0 + 1
	var y1 = y0 + 1
	var z1 = z0 + 1

	# calculating interpolation weights
	var tx = clampf(grid_x - x0, 0.0, 1.0)
	var ty = clampf(grid_y - y0, 0.0, 1.0)
	var tz = clampf(grid_z - z0, 0.0, 1.0)

	# reading the eight neighbouring velocities
	var c000 = grid_velocity(z0, x0, y0)
	var c100 = grid_velocity(z0, x1, y0)
	var c010 = grid_velocity(z0, x0, y1)
	var c110 = grid_velocity(z0, x1, y1)

	var c001 = grid_velocity(z1, x0, y0)
	var c101 = grid_velocity(z1, x1, y0)
	var c011 = grid_velocity(z1, x0, y1)
	var c111 = grid_velocity(z1, x1, y1)

	# interpolating along the x axis
	var c00 = c000.lerp(c100, tx)
	var c10 = c010.lerp(c110, tx)
	var c01 = c001.lerp(c101, tx)
	var c11 = c011.lerp(c111, tx)

	# interpolating along the y axis
	var c0 = c00.lerp(c10, ty)
	var c1 = c01.lerp(c11, ty)

	# interpolating along the z axis
	return c0.lerp(c1, tz)


func _process(delta):

	# updating every particle
	for i in range(particle_count):

		var position = particle_positions[i]

		# sampling interpolated velocity
		var velocity = get_velocity(position)

		# converting physical velocity to world displacement
		var displacement = velocity * (
			delta * playback_speed / grid_spacing
		) * (world_size / 14.0)

		# updating particle position
		position += displacement

		# recycling particles outside the volume
		if (
			position.x < -1.5 or position.x > 1.5 or
			position.y < -1.5 or position.y > 1.5 or
			position.z < -1.5 or position.z > 1.5
		):
			position = spawn_particle()

		particle_positions[i] = position

		particle_mesh.set_instance_transform(
			i,
			Transform3D(Basis(), position)
		)
