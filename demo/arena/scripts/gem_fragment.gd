extends RigidBody2D

var fragment_color := Color.WHITE
var fragment_size := 8.0
var lifetime := 1.35
var age := 0.0
var polygon := PackedVector2Array()

func _ready() -> void:
	add_to_group("experiment_transient")
	collision_layer = 2
	collision_mask = 3

func configure(color: Color, size_value: float, launch_velocity: Vector2, spin: float) -> void:
	fragment_color = color
	fragment_size = size_value
	linear_velocity = launch_velocity
	angular_velocity = spin
	gravity_scale = 1.0
	linear_damp = 0.25
	angular_damp = 0.35
	continuous_cd = RigidBody2D.CCD_MODE_CAST_SHAPE
	polygon = PackedVector2Array([
		Vector2(-fragment_size * 0.75, fragment_size * 0.55),
		Vector2(fragment_size * 0.15, -fragment_size),
		Vector2(fragment_size, fragment_size * 0.45)
	])
	var collision := CollisionShape2D.new()
	var shape := ConvexPolygonShape2D.new()
	shape.points = polygon
	collision.shape = shape
	add_child(collision)
	var material := PhysicsMaterial.new()
	material.bounce = 0.46
	material.friction = 0.38
	physics_material_override = material
	queue_redraw()

func _process(delta: float) -> void:
	age += delta
	if age > lifetime:
		queue_free()
		return
	if age > lifetime * 0.58:
		modulate.a = 1.0 - (age - lifetime * 0.58) / (lifetime * 0.42)

func _draw() -> void:
	if polygon.is_empty(): return
	draw_colored_polygon(polygon, fragment_color.darkened(0.18))
	draw_polyline(PackedVector2Array(polygon + PackedVector2Array([polygon[0]])), Color(fragment_color.lightened(0.5), 0.95), 1.1, true)
	draw_line(polygon[0] * 0.45, polygon[1] * 0.42, Color.WHITE, 1.0, true)
