
extends MeshInstance3D

func _ready():

	# creating the wireframe mesh
	var wire_mesh = ImmediateMesh.new()

	# selecting colour based on the parent volume
	var line_color = Color("#00D9FF")

	if get_parent().name == "NeuralNetwork":
		line_color = Color("#A855F7")

	# creating the line material
	var material = StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.albedo_color = line_color
	material.emission_enabled = true
	material.emission = line_color
	material.emission_energy_multiplier = 0.5

	# defining the eight cube corners
	var corners = [
		Vector3(-1.5, -1.5, -1.5),
		Vector3( 1.5, -1.5, -1.5),
		Vector3( 1.5,  1.5, -1.5),
		Vector3(-1.5,  1.5, -1.5),
		Vector3(-1.5, -1.5,  1.5),
		Vector3( 1.5, -1.5,  1.5),
		Vector3( 1.5,  1.5,  1.5),
		Vector3(-1.5,  1.5,  1.5)
	]

	# connecting the cube corners
	var edges = [
		[0, 1], [1, 2], [2, 3], [3, 0],
		[4, 5], [5, 6], [6, 7], [7, 4],
		[0, 4], [1, 5], [2, 6], [3, 7]
	]

	# drawing all twelve edges
	wire_mesh.surface_begin(Mesh.PRIMITIVE_LINES, material)

	for edge in edges:
		wire_mesh.surface_add_vertex(corners[edge[0]])
		wire_mesh.surface_add_vertex(corners[edge[1]])

	wire_mesh.surface_end()

	mesh = wire_mesh
