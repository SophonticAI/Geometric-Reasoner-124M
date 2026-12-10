extends Control

var paused := false
var icon_color := Color(0.88, 0.94, 1.0, 0.9)

func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE

func set_paused(value: bool) -> void:
	paused = value
	icon_color = Color("#5de3ff") if paused else Color(0.88, 0.94, 1.0, 0.9)
	queue_redraw()

func _draw() -> void:
	var center := size * 0.5
	if paused:
		draw_rect(Rect2(center + Vector2(-6, -7), Vector2(4, 14)), icon_color, true)
		draw_rect(Rect2(center + Vector2(2, -7), Vector2(4, 14)), icon_color, true)
	else:
		var triangle := PackedVector2Array([
			center + Vector2(-4, -8),
			center + Vector2(8, 0),
			center + Vector2(-4, 8)
		])
		draw_colored_polygon(triangle, icon_color)
