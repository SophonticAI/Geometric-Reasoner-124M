extends Node2D

var flash_color := Color.WHITE
var age := 0.0
var lifetime := 0.28

func _ready() -> void:
	add_to_group("experiment_transient")

func configure(color: Color) -> void:
	flash_color = color
	queue_redraw()

func _process(delta: float) -> void:
	age += delta
	if age >= lifetime:
		queue_free()
		return
	queue_redraw()

func _draw() -> void:
	var progress := age / lifetime
	var alpha := 1.0 - progress
	draw_circle(Vector2.ZERO, 10.0 + progress * 24.0, Color(flash_color, alpha * 0.13))
	draw_arc(Vector2.ZERO, 8.0 + progress * 28.0, 0.0, TAU, 32, Color(flash_color.lightened(0.5), alpha * 0.9), 2.0, true)
	for i in range(8):
		var direction := Vector2.from_angle(TAU * float(i) / 8.0 + 0.22)
		draw_line(direction * (8.0 + progress * 9.0), direction * (18.0 + progress * 28.0), Color.WHITE, alpha * 0.75, true)
