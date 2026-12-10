extends RigidBody2D

signal result_landed(kind: String, success: bool)

const IMPACT_SOUND: AudioStream = preload("res://assets/audio/glass-pebble-impact.wav")
const SHATTER_SOUNDS := [
	preload("res://assets/audio/crash1.wav"),
	preload("res://assets/audio/crash2.wav"),
	preload("res://assets/audio/crash3.wav"),
]
const MIN_IMPACT_SPEED := 38.0
const IMPACT_COOLDOWN_MS := 85
const MIN_COLLISION_RADIUS := 4.5
const SETTLE_LINEAR_SPEED := 7.0
const SETTLE_ANGULAR_SPEED := 0.55
const SETTLE_TIME := 0.65
const JAR_COLLISION_ENABLE_Y := 218.0
const SHATTER_SAFETY_Y := 680.0
const GemFragment = preload("res://scripts/gem_fragment.gd")
const ShatterFlash = preload("res://scripts/shatter_flash.gd")
const ImpactResultText = preload("res://scripts/impact_result_text.gd")

var gem_color := Color("#3de9ff")
var radius := 22.0
var vertices := 10
var points := PackedVector2Array()
var gem_kind := "random"
var impact_player: AudioStreamPlayer2D
var last_impact_ms := -1000
var shatter_on_impact := false
var shattered := false
var trial_kind := ""
var trial_success := false
var feedback_emitted := false
var has_contacted := false
var settle_elapsed := 0.0
var jar_collisions_enabled := false

func _ready() -> void:
	add_to_group("experiment_transient")
	# Layer 1 is the container; layer 2 is gems and fragments. While airborne,
	# gems see only the container so newly spawned gems cannot collide overhead.
	collision_layer = 2
	collision_mask = 1
	contact_monitor = true
	max_contacts_reported = 8
	impact_player = AudioStreamPlayer2D.new()
	impact_player.stream = IMPACT_SOUND
	impact_player.max_distance = 1100.0
	impact_player.attenuation = 0.35
	add_child(impact_player)
	body_entered.connect(_on_body_entered)

func _physics_process(delta: float) -> void:
	if not jar_collisions_enabled and global_position.y >= JAR_COLLISION_ENABLE_Y:
		jar_collisions_enabled = true
		collision_mask = 3
	if shatter_on_impact:
		if not shattered and global_position.y >= SHATTER_SAFETY_Y:
			shattered = true
			_emit_result_feedback()
			_shatter.call_deferred(linear_velocity)
		return
	if shattered or freeze or not has_contacted:
		return
	if linear_velocity.length() <= SETTLE_LINEAR_SPEED and absf(angular_velocity) <= SETTLE_ANGULAR_SPEED:
		settle_elapsed += delta
		if settle_elapsed >= SETTLE_TIME:
			linear_velocity = Vector2.ZERO
			angular_velocity = 0.0
			freeze_mode = RigidBody2D.FREEZE_MODE_STATIC
			freeze = true
	else:
		settle_elapsed = 0.0

func configure(rng: RandomNumberGenerator) -> void:
	gem_kind = "random"
	var palette := [
		Color("#20d9ff"), Color("#7857ff"), Color("#f14cff"),
		Color("#20e6a1"), Color("#ffb52e"), Color("#ff4268"),
		Color("#59a6ff"), Color("#d9efff")
	]
	gem_color = palette[rng.randi_range(0, palette.size() - 1)]
	radius = 22.0 * rng.randf_range(0.88, 1.13)
	vertices = [8, 10, 12][rng.randi_range(0, 2)]
	mass = radius / 20.0
	gravity_scale = 1.18
	linear_damp = 0.12
	angular_damp = 0.22
	continuous_cd = RigidBody2D.CCD_MODE_CAST_SHAPE
	_build_shape(rng.randf_range(0.86, 1.08))
	queue_redraw()

func configure_flip(rng: RandomNumberGenerator) -> void:
	gem_kind = "flip"
	var palette := [Color("#24cb8d"), Color("#2fd99a"), Color("#35e0a1"), Color("#52e8b3")]
	gem_color = palette[rng.randi_range(0, palette.size() - 1)]
	radius = 22.0 * rng.randf_range(0.88, 1.13)
	vertices = [8, 10, 12][rng.randi_range(0, 2)]
	_apply_physics(rng.randf_range(0.86, 1.08), 0.34, 0.48)
	queue_redraw()

func configure_family(rng: RandomNumberGenerator, family: String) -> void:
	gem_kind = "flip"
	var base_color := _family_color(family)
	var variants := [base_color.darkened(0.08), base_color, base_color.lightened(0.08), base_color.lightened(0.15)]
	gem_color = variants[rng.randi_range(0, variants.size() - 1)]
	radius = 22.0 * rng.randf_range(0.88, 1.13)
	vertices = [8, 10, 12][rng.randi_range(0, 2)]
	_apply_physics(rng.randf_range(0.86, 1.08), 0.34, 0.48)
	queue_redraw()

func _family_color(family: String) -> Color:
	match family.to_upper():
		"C1": return Color("#25cfff")
		"C2": return Color("#35e0a1")
		"C4": return Color("#9868ff")
		"D1": return Color("#f4c95d")
		"D2": return Color("#ff8a3d")
		"D3": return Color("#f05bd8")
		_: return Color("#35e0a1")

func configure_hold(rng: RandomNumberGenerator) -> void:
	gem_kind = "hold"
	var palette := [Color("#7657ff"), Color("#875cff"), Color("#9868ff"), Color("#aa72ff")]
	gem_color = palette[rng.randi_range(0, palette.size() - 1)]
	radius = 22.0 * rng.randf_range(0.88, 1.13)
	vertices = [8, 10, 12][rng.randi_range(0, 2)]
	_apply_physics(rng.randf_range(0.86, 1.08), 0.34, 0.48)
	queue_redraw()

func arm_failure() -> void:
	shatter_on_impact = true

func apply_size_scale(multiplier: float) -> void:
	if is_equal_approx(multiplier, 1.0):
		return
	var original_radius := radius
	var collision_multiplier: float = maxf(multiplier, MIN_COLLISION_RADIUS / original_radius)
	var collision_points := points.duplicate()
	for index in points.size():
		points[index] *= multiplier
		collision_points[index] *= collision_multiplier
	radius *= multiplier
	for child in get_children():
		if child is CollisionShape2D and child.shape is ConvexPolygonShape2D:
			child.shape.points = collision_points
	mass = max(0.08, radius / 20.0)
	queue_redraw()

func set_trial_result(kind: String, success: bool) -> void:
	trial_kind = kind
	trial_success = success

func _apply_physics(aspect: float, bounce: float, friction: float) -> void:
	mass = radius / 20.0
	gravity_scale = 1.18
	linear_damp = 0.12
	angular_damp = 0.22
	continuous_cd = RigidBody2D.CCD_MODE_CAST_SHAPE
	_build_shape(aspect, bounce, friction)

func _build_shape(aspect: float, bounce: float = 0.34, friction: float = 0.48) -> void:
	points.clear()
	for i in range(vertices):
		var angle := TAU * float(i) / float(vertices) - PI * 0.5
		points.append(Vector2(cos(angle) * radius * aspect, sin(angle) * radius))
	var collision := CollisionShape2D.new()
	var shape := ConvexPolygonShape2D.new()
	shape.points = points
	collision.shape = shape
	add_child(collision)
	var material := PhysicsMaterial.new()
	material.bounce = bounce
	material.friction = friction
	physics_material_override = material

func _draw() -> void:
	if points.is_empty():
		return
	# Soft colored halo and a jewel-cut silhouette.
	for i in range(5, 0, -1):
		draw_circle(Vector2.ZERO, radius + float(i) * 3.0, Color(gem_color, 0.018 * i))
	draw_colored_polygon(points, gem_color.darkened(0.28))
	draw_polyline(PackedVector2Array(points + PackedVector2Array([points[0]])), Color(gem_color.lightened(0.48), 0.9), 1.5, true)

	# Facets converge on an off-centre table, creating directional sparkle.
	var table_center := Vector2(-radius * 0.16, -radius * 0.18)
	var inner := PackedVector2Array()
	for i in range(vertices):
		inner.append(points[i] * 0.48 + table_center * 0.52)
	for i in range(vertices):
		var next := (i + 1) % vertices
		var facet := PackedVector2Array([points[i], points[next], inner[next], inner[i]])
		var shade := 0.18 if i % 3 == 0 else (0.04 if i % 2 == 0 else -0.13)
		var facet_color := gem_color.lightened(shade) if shade >= 0.0 else gem_color.darkened(-shade)
		draw_colored_polygon(facet, Color(facet_color, 0.92))
		draw_polyline(PackedVector2Array([points[i], inner[i]]), Color(0.82, 0.96, 1.0, 0.25), 0.8, true)
	draw_colored_polygon(inner, Color(gem_color.lightened(0.34), 0.94))
	draw_polyline(PackedVector2Array(inner + PackedVector2Array([inner[0]])), Color.WHITE, 1.0, true)

	# Hard specular streak from the same upper-left studio light as the cups.
	draw_circle(Vector2(-radius * 0.36, -radius * 0.38), radius * 0.14, Color(1, 1, 1, 0.9))
	draw_line(Vector2(-radius * 0.52, -radius * 0.18), Vector2(-radius * 0.1, -radius * 0.54), Color(1, 1, 1, 0.62), 2.0, true)

func _on_body_entered(body: Node) -> void:
	has_contacted = true
	var relative_velocity := linear_velocity
	if body is RigidBody2D:
		relative_velocity -= body.linear_velocity
	var impact_speed := relative_velocity.length()
	_emit_result_feedback()
	# Failure behavior has priority over sound deduplication: the very first
	# contact with glass, a settled gem, or another falling gem always shatters.
	if shatter_on_impact and not shattered:
		shattered = true
		_shatter.call_deferred(relative_velocity)
		return
	# A normal gem/gem contact is reported by both bodies; let only the lower
	# instance ID produce the clink so successful-gem audio stays crisp.
	if body is RigidBody2D and get_instance_id() > body.get_instance_id():
		return
	if impact_speed < MIN_IMPACT_SPEED:
		return
	var now := Time.get_ticks_msec()
	if now - last_impact_ms < IMPACT_COOLDOWN_MS:
		return
	last_impact_ms = now
	# Stronger collisions are louder; small randomized pitch changes keep a
	# pile of identical stones from sounding like repeated samples.
	var strength: float = clamp((impact_speed - MIN_IMPACT_SPEED) / 360.0, 0.0, 1.0)
	impact_player.volume_db = lerp(-16.0, -1.5, sqrt(strength))
	impact_player.pitch_scale = randf_range(0.91, 1.09)
	impact_player.play()

func _emit_result_feedback() -> void:
	if feedback_emitted or trial_kind.is_empty() or not is_inside_tree(): return
	feedback_emitted = true
	result_landed.emit(trial_kind, trial_success)
	var cup_center_x: float = 360.0 if global_position.x < 720.0 else 1080.0
	var feedback_name := "ImpactFeedbackLeft" if cup_center_x < 720.0 else "ImpactFeedbackRight"
	var existing_feedback := get_parent().get_node_or_null(feedback_name)
	var result_word: String = "SUCCESS" if trial_success else "FAILURE"
	var color: Color = Color("#ffffff") if trial_success else Color("#ff5d70")
	if existing_feedback != null:
		existing_feedback.z_as_relative = false
		existing_feedback.z_index = 1000
		existing_feedback.configure(trial_kind.to_upper() + " " + result_word, color)
		return
	var feedback := ImpactResultText.new()
	feedback.name = feedback_name
	feedback.z_as_relative = false
	feedback.z_index = 1000
	feedback.global_position = Vector2(cup_center_x, 370.0)
	feedback.configure(trial_kind.to_upper() + " " + result_word, color)
	get_parent().add_child(feedback)

func _shatter(impact_velocity: Vector2) -> void:
	if not is_inside_tree(): return
	var world := get_parent()
	var impact_position := global_position
	var inherited_x: float = clamp(impact_velocity.x * 0.16, -55.0, 55.0)
	var size_factor: float = radius / 22.0
	for i in range(11):
		var fragment := GemFragment.new()
		fragment.global_position = impact_position + Vector2(randf_range(-5.0, 5.0), randf_range(-15.0, -10.0)) * size_factor
		var angle := randf_range(-PI * 0.92, -PI * 0.08)
		var speed := randf_range(105.0, 235.0)
		fragment.configure(Color("#ff334f").lightened(randf_range(0.0, 0.18)), randf_range(4.5, 8.5) * size_factor, Vector2.from_angle(angle) * speed * max(0.45, size_factor) + Vector2(inherited_x, -20.0), randf_range(-8.0, 8.0))
		world.add_child(fragment)
	var flash := ShatterFlash.new()
	flash.global_position = impact_position
	flash.configure(gem_color)
	world.add_child(flash)
	var shatter_audio := AudioStreamPlayer2D.new()
	shatter_audio.stream = SHATTER_SOUNDS[randi_range(0, SHATTER_SOUNDS.size() - 1)]
	shatter_audio.global_position = impact_position
	shatter_audio.volume_db = -0.5
	shatter_audio.pitch_scale = randf_range(1.22, 1.38)
	shatter_audio.finished.connect(shatter_audio.queue_free)
	world.add_child(shatter_audio)
	shatter_audio.play()
	queue_free()
