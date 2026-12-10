extends Control

signal close_requested

const INK := Color("#03070d")
const PANEL := Color("#08111c")
const WHITE := Color("#eef4ff")
const MUTED := Color("#93a4b9")
const CYAN := Color("#5de3ff")
const MINT := Color("#66f2bd")
const RULE := Color(0.38, 0.62, 0.78, 0.2)

var font: Font
var levels: Array[String] = []
var families: Array[String] = []
var model_names: Array[String] = []
var values: Dictionary = {}
var level_index := 0
var chart_mode := "bar"
var previous_level_button: Button
var next_level_button: Button
var mode_button: Button
var level_label: Label

func _ready() -> void:
	font = ThemeDB.fallback_font
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_STOP
	_build_controls()
	hide()

func configure(data: Dictionary) -> void:
	levels.assign(data.get("levels", []))
	families.assign(data.get("families", []))
	model_names.assign(data.get("model_names", []))
	values = data.get("values", {})
	level_index = maxi(0, levels.size() - 1)
	_update_controls()
	queue_redraw()

func open() -> void:
	if levels.is_empty() or families.is_empty():
		return
	show()
	move_to_front()
	queue_redraw()

func _build_controls() -> void:
	var close_button := Button.new()
	close_button.position = Vector2(1244, 124)
	close_button.size = Vector2(42, 34)
	close_button.text = "×"
	close_button.tooltip_text = "Close graph summary"
	close_button.add_theme_font_size_override("font_size", 18)
	close_button.add_theme_color_override("font_color", MUTED)
	close_button.add_theme_stylebox_override("normal", _button_style(Color("#0a1420"), RULE))
	close_button.add_theme_stylebox_override("hover", _button_style(Color("#132235"), CYAN))
	close_button.pressed.connect(func(): hide(); close_requested.emit())
	add_child(close_button)

	previous_level_button = Button.new()
	previous_level_button.position = Vector2(550, 190)
	previous_level_button.size = Vector2(42, 34)
	previous_level_button.text = "‹"
	previous_level_button.tooltip_text = "Previous difficulty level"
	previous_level_button.add_theme_font_size_override("font_size", 18)
	previous_level_button.add_theme_stylebox_override("normal", _button_style(Color("#0a1420"), RULE))
	previous_level_button.add_theme_stylebox_override("hover", _button_style(Color("#132235"), CYAN))
	previous_level_button.pressed.connect(_previous_level)
	add_child(previous_level_button)

	level_label = Label.new()
	level_label.position = Vector2(602, 190)
	level_label.size = Vector2(236, 34)
	level_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	level_label.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	level_label.add_theme_font_size_override("font_size", 13)
	level_label.add_theme_color_override("font_color", WHITE)
	add_child(level_label)

	next_level_button = Button.new()
	next_level_button.position = Vector2(848, 190)
	next_level_button.size = Vector2(42, 34)
	next_level_button.text = "›"
	next_level_button.tooltip_text = "Next difficulty level"
	next_level_button.add_theme_font_size_override("font_size", 18)
	next_level_button.add_theme_stylebox_override("normal", _button_style(Color("#0a1420"), RULE))
	next_level_button.add_theme_stylebox_override("hover", _button_style(Color("#132235"), CYAN))
	next_level_button.pressed.connect(_next_level)
	add_child(next_level_button)

	mode_button = Button.new()
	mode_button.position = Vector2(1070, 190)
	mode_button.size = Vector2(176, 34)
	mode_button.tooltip_text = "Switch between bar and line charts"
	mode_button.add_theme_font_size_override("font_size", 10)
	mode_button.add_theme_color_override("font_color", WHITE)
	mode_button.add_theme_stylebox_override("normal", _button_style(Color("#0a1420"), Color(CYAN, 0.35)))
	mode_button.add_theme_stylebox_override("hover", _button_style(Color("#132235"), CYAN))
	mode_button.pressed.connect(_toggle_chart_mode)
	add_child(mode_button)

func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color(INK, 0.94))
	var panel := Rect2(120, 92, 1200, 716)
	draw_style_box(_panel_style(PANEL, 22, Color(CYAN, 0.24)), panel)
	draw_line(Vector2(150, 242), Vector2(1290, 242), RULE, 1.0)
	_center_text("EXPERIMENT GRAPH SUMMARY", Vector2(720, 140), 22, WHITE, 1.8)
	_center_text("STRICT FLIP SUCCESS BY FAMILY", Vector2(720, 168), 10, MUTED, 0.9)
	if levels.is_empty() or families.is_empty():
		_center_text("NO COMPARABLE RESULTS", Vector2(720, 470), 18, MUTED, 1.0)
		return
	_draw_model_chart(0, Rect2(150, 260, 540, 500), CYAN)
	_draw_model_chart(1, Rect2(750, 260, 540, 500), MINT)

func _draw_model_chart(model_index: int, panel_rect: Rect2, accent: Color) -> void:
	draw_style_box(_panel_style(Color("#060d16"), 14, Color(accent, 0.26)), panel_rect)
	var name := model_names[model_index] if model_index < model_names.size() else ("LEFT MODEL" if model_index == 0 else "RIGHT MODEL")
	_draw_model_title(name, Vector2(panel_rect.get_center().x, panel_rect.position.y + 29), accent)
	draw_line(Vector2(panel_rect.position.x + 20, panel_rect.position.y + 52), Vector2(panel_rect.end.x - 20, panel_rect.position.y + 52), Color(accent, 0.18), 1.0)
	var chart_rect := Rect2(panel_rect.position + Vector2(58, 78), Vector2(panel_rect.size.x - 88, 340))
	_draw_axes(chart_rect)
	if chart_mode == "bar":
		_draw_single_bar_chart(chart_rect, model_index)
	else:
		_draw_single_line_chart(chart_rect, model_index, accent)
	_center_text("FAMILY", Vector2(panel_rect.get_center().x, panel_rect.end.y - 14), 9, MUTED, 0.7)

func _draw_model_title(text: String, center: Vector2, color: Color) -> void:
	const FONT_SIZE := 13
	const MAX_WIDTH := 470.0
	if font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE).x <= MAX_WIDTH:
		_center_text(text, center, FONT_SIZE, color, 0.5)
		return
	var words := text.split(" ", false)
	var split_index := maxi(1, words.size() / 2)
	_center_text(" ".join(words.slice(0, split_index)), center + Vector2(0, -8), FONT_SIZE, color, 0.35)
	_center_text(" ".join(words.slice(split_index)), center + Vector2(0, 8), FONT_SIZE, color, 0.35)

func _draw_axes(rect: Rect2) -> void:
	for step in range(5):
		var percentage := 100 - step * 25
		var y := rect.position.y + rect.size.y * float(step) / 4.0
		draw_line(Vector2(rect.position.x, y), Vector2(rect.end.x, y), Color(MUTED, 0.12), 1.0)
		_right_text("%d%%" % percentage, Vector2(rect.position.x - 16, y + 4), 10, MUTED)
	draw_line(Vector2(rect.position.x, rect.position.y), Vector2(rect.position.x, rect.end.y), Color(MUTED, 0.38), 1.0)
	draw_line(Vector2(rect.position.x, rect.end.y), Vector2(rect.end.x, rect.end.y), Color(MUTED, 0.38), 1.0)

func _draw_single_bar_chart(rect: Rect2, model_index: int) -> void:
	var group_width := rect.size.x / float(families.size())
	var bar_width := minf(44.0, group_width * 0.58)
	for family_index in families.size():
		var family := families[family_index]
		var center_x := rect.position.x + group_width * (float(family_index) + 0.5)
		var percentage := _percentage_for(family, model_index)
		if percentage < 0.0:
			continue
		var height := maxf(2.0, rect.size.y * percentage / 100.0)
		var bar := Rect2(center_x - bar_width * 0.5, rect.end.y - height, bar_width, height)
		var color := _family_color(family)
		draw_style_box(_panel_style(Color(color, 0.76), 5, Color(color, 0.95)), bar)
		_center_text(_format_percentage(percentage), Vector2(center_x, maxf(rect.position.y + 13, bar.position.y - 9)), 10, WHITE)
		_center_text(family, Vector2(center_x, rect.end.y + 34), 13, _family_color(family), 0.7)

func _draw_single_line_chart(rect: Rect2, model_index: int, accent: Color) -> void:
	var group_width := rect.size.x / float(families.size())
	var points := PackedVector2Array()
	var point_families: Array[String] = []
	for family_index in families.size():
		var family := families[family_index]
		var percentage := _percentage_for(family, model_index)
		var center_x := rect.position.x + group_width * (float(family_index) + 0.5)
		_center_text(family, Vector2(center_x, rect.end.y + 34), 13, _family_color(family), 0.7)
		if percentage < 0.0:
			continue
		points.append(Vector2(center_x, rect.end.y - rect.size.y * percentage / 100.0))
		point_families.append(family)
	if points.size() > 1:
		draw_polyline(points, Color(accent, 0.9), 3.0, true)
	for point_index in points.size():
		var point := points[point_index]
		var family := point_families[point_index]
		draw_circle(point, 8, Color(PANEL, 1.0))
		draw_circle(point, 5, _family_color(family))
		_center_text(_format_percentage(_percentage_for(family, model_index)), point + Vector2(0, -15), 10, WHITE)

func _percentage_for(family: String, model_index: int) -> float:
	if levels.is_empty() or level_index < 0 or level_index >= levels.size():
		return -1.0
	var level_values: Dictionary = values.get(levels[level_index], {})
	var family_values: Array = level_values.get(family, [])
	if model_index >= family_values.size():
		return -1.0
	var result: Dictionary = family_values[model_index]
	var total := int(result.get("total", 0))
	return -1.0 if total <= 0 else float(result.get("success", 0)) * 100.0 / float(total)

func _previous_level() -> void:
	if levels.size() <= 1:
		return
	level_index = wrapi(level_index - 1, 0, levels.size())
	_update_controls()
	queue_redraw()

func _next_level() -> void:
	if levels.size() <= 1:
		return
	level_index = wrapi(level_index + 1, 0, levels.size())
	_update_controls()
	queue_redraw()

func _toggle_chart_mode() -> void:
	chart_mode = "line" if chart_mode == "bar" else "bar"
	_update_controls()
	queue_redraw()

func _update_controls() -> void:
	if level_label == null:
		return
	level_label.text = "%s  ·  SHARED DIFFICULTY" % (levels[level_index] if not levels.is_empty() else "NO LEVEL")
	var can_cycle := levels.size() > 1
	previous_level_button.disabled = not can_cycle
	next_level_button.disabled = not can_cycle
	previous_level_button.modulate = Color.WHITE if can_cycle else Color(0.45, 0.5, 0.58, 0.5)
	next_level_button.modulate = Color.WHITE if can_cycle else Color(0.45, 0.5, 0.58, 0.5)
	level_label.modulate = Color.WHITE if can_cycle else Color(0.62, 0.67, 0.75, 0.72)
	mode_button.text = "SHOW LINE GRAPH" if chart_mode == "bar" else "SHOW BAR CHART"

func _format_percentage(value: float) -> String:
	return "%d%%" % roundi(value) if is_equal_approx(value, roundf(value)) else "%.1f%%" % value

func _family_color(family: String) -> Color:
	match family.to_upper():
		"C1": return Color("#25cfff")
		"C2": return Color("#35e0a1")
		"C4": return Color("#9868ff")
		"D1": return Color("#f4c95d")
		"D2": return Color("#ff8a3d")
		"D3": return Color("#f05bd8")
		_: return MUTED

func _center_text(text: String, center: Vector2, font_size: int, color: Color, tracking: float = 0.0) -> void:
	var width := font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x + float(maxi(0, text.length() - 1)) * tracking
	var x := center.x - width * 0.5
	if tracking <= 0.0:
		draw_string(font, Vector2(x, center.y), text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, color)
		return
	for character in text:
		draw_string(font, Vector2(x, center.y), character, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, color)
		x += font.get_string_size(character, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x + tracking

func _right_text(text: String, anchor: Vector2, font_size: int, color: Color) -> void:
	var width := font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x
	draw_string(font, Vector2(anchor.x - width, anchor.y), text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, color)

func _panel_style(fill: Color, radius: int, border: Color) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = fill
	style.border_color = border
	style.set_border_width_all(1)
	style.set_corner_radius_all(radius)
	return style

func _button_style(fill: Color, border: Color) -> StyleBoxFlat:
	var style := _panel_style(fill, 8, border)
	style.content_margin_left = 10
	style.content_margin_right = 10
	return style
