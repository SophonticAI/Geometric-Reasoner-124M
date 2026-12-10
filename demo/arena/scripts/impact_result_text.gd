extends Node2D

var message := ""
var text_color := Color.WHITE
var font: Font
var age := 0.0
var lifetime := 1.45

func _ready() -> void:
	add_to_group("experiment_transient")
	z_as_relative = false
	z_index = 1000

func configure(value: String, color: Color) -> void:
	message = value
	text_color = color
	font = ThemeDB.fallback_font
	age = 0.0
	modulate.a = 1.0
	scale = Vector2.ONE * 0.94
	queue_redraw()

func _process(delta: float) -> void:
	age += delta
	var progress: float = clamp(age / lifetime, 0.0, 1.0)
	scale = Vector2.ONE * lerp(0.94, 1.14, progress)
	modulate.a = 1.0 - smoothstep(0.12, 1.0, progress)
	queue_redraw()
	if age >= lifetime:
		queue_free()

func _draw() -> void:
	if message.is_empty() or font == null: return
	var font_size := 24
	var width := font.get_string_size(message, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x
	var origin := Vector2(-width * 0.5, 0)
	# Restrained bloom and shadow keep the text legible over reflective glass.
	draw_string(font, origin + Vector2(0, 2), message, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color(0, 0, 0, 0.72))
	draw_string(font, origin, message, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, text_color)
