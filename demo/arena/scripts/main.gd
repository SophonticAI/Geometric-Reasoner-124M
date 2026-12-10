extends Control

signal trial_displayed(trial: Dictionary, trial_number: int, total_trials: int)
signal experiment_completed(summary: Dictionary)

const INK := Color("#050910")
const PANEL := Color("#0a111c")
const WHITE := Color("#eef4ff")
const MUTED := Color("#748195")
const DATA_LABEL := Color("#a8b7ca")
const CYAN := Color("#5de3ff")
const MINT := Color("#66f2bd")
const FLIP_GREEN := Color("#35e0a1")
const HOLD_VIOLET := Color("#9868ff")
const SPEED_INTERVALS := [4.0, 3.0, 2.0, 1.0, 0.5, 0.25]

var font: Font
var rng := RandomNumberGenerator.new()
var flip_success_counts := [0, 0]
var hold_success_counts := [0, 0]
var play_button: Button
var speed_slider: HSlider
var speed_label: Label
var volume_slider: HSlider
var mute_button: Button
var master_bus_index := 0
var graph_summary_button: Button
var graph_summary_overlay: Control
var is_playing := false
var playback_interval_seconds := 4.0
var playback_icon: Control
var trial_queue: Array = []
var trial_cursor := 0
var playback_elapsed := 0.0
var current_trial: Dictionary = {}
var experiment_generation := 0
var gem_size_scale := 1.0
var experiment_title := "PERTURBATION TEST"
var experiment_complexity := "NO EXPERIMENT LOADED"
var model_display_names := ["MODEL 1", "MODEL 2"]
var run_flip_success := [0, 0]
var run_hold_success := [0, 0]
var run_failures := [0, 0]
var active_families: Array[String] = []
var family_success_counts: Array[Dictionary] = [{}, {}]
var family_trial_totals: Dictionary = {}
var percentage_decimals_active := false

const Gemstone = preload("res://scripts/gemstone.gd")
const PlaybackIcon = preload("res://scripts/playback_icon.gd")
const GraphSummaryOverlay = preload("res://scripts/graph_summary_overlay.gd")

func _ready() -> void:
	font = ThemeDB.fallback_font
	rng.randomize()
	resized.connect(queue_redraw)
	_build_physics_containers()
	_build_playback_controls()
	_build_audio_controls()
	_build_graph_summary_controls()
	if "--demo-gems" in OS.get_cmdline_user_args():
		for i in range(8):
			_drop_gemstone(i % 2, "flip" if i < 4 else "hold")
		_capture_demo_frame()
	elif "--demo-failures" in OS.get_cmdline_user_args():
		for i in range(6):
			_drop_gemstone(i % 2, "flip" if i < 3 else "hold", true)
		_capture_demo_frame(1.45)
	queue_redraw()

func _process(delta: float) -> void:
	if not is_playing or trial_queue.is_empty() or trial_cursor >= trial_queue.size():
		return
	playback_elapsed += delta
	if playback_elapsed >= playback_interval_seconds:
		playback_elapsed = 0.0
		_advance_trial()

func _capture_demo_frame(delay: float = 3.8) -> void:
	await get_tree().create_timer(delay).timeout
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("/private/tmp/sophontic-gem-final.png")
	get_tree().quit()

func _draw() -> void:
	var viewport := size
	var scale_factor: float = min(viewport.x / 1440.0, viewport.y / 900.0)
	var origin := (viewport - Vector2(1440, 900) * scale_factor) * 0.5
	draw_set_transform(origin, 0.0, Vector2.ONE * scale_factor)
	_draw_background()
	_draw_header()
	_draw_arena_panel()
	_draw_cup(Vector2(120, 190), Vector2(480, 530), model_display_names[0], CYAN, 0)
	_draw_cup(Vector2(840, 190), Vector2(480, 530), model_display_names[1], MINT, 1)
	_draw_trial_panel()
	draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)

func _draw_background() -> void:
	draw_rect(Rect2(0, 0, 1440, 900), INK)
	for i in range(12):
		var alpha := 0.025 - i * 0.0013
		draw_circle(Vector2(720, 410), 650.0 - i * 42.0, Color(0.06, 0.2, 0.3, alpha))
	for x in range(0, 1441, 90):
		draw_line(Vector2(x, 0), Vector2(x, 900), Color(0.2, 0.55, 0.7, 0.018), 1.0)
	for y in range(0, 901, 90):
		draw_line(Vector2(0, y), Vector2(1440, y), Color(0.2, 0.55, 0.7, 0.018), 1.0)

func _draw_header() -> void:
	_center_text(experiment_title, Vector2(720, 35), 24, WHITE, 2.3)
	_center_text(experiment_complexity, Vector2(720, 59), 10, DATA_LABEL, 1.0)

	var progress_rect := Rect2(410, 77, 620, 9)
	draw_style_box(_panel_style(Color("#101a28"), 5.0), progress_rect)
	var progress := 0.0 if trial_queue.is_empty() else float(trial_cursor) / float(trial_queue.size())
	if progress > 0.0:
		draw_style_box(_panel_style(Color(MINT, 0.82), 5.0), Rect2(progress_rect.position, Vector2(progress_rect.size.x * progress, progress_rect.size.y)))
	_center_text("TEST PROGRESS", Vector2(350, 85), 9, DATA_LABEL, 0.8)
	_center_text("%d / %d" % [trial_cursor, trial_queue.size()], Vector2(1084, 85), 11, WHITE, 0.8)
	draw_line(Vector2(52, 108), Vector2(1388, 108), Color(0.45, 0.65, 0.8, 0.16), 1.0)

func _draw_arena_panel() -> void:
	var rect := Rect2(34, 132, 1372, 682)
	draw_style_box(_panel_style(Color(0.17, 0.3, 0.42, 0.28), 28.0), rect)
	for i in range(4):
		draw_arc(Vector2(720, 480), 120.0 + i * 75.0, PI, TAU, 90, Color(0.2, 0.7, 0.9, 0.025), 1.0)

func _draw_cup(pos: Vector2, cup_size: Vector2, label: String, accent: Color, cup_index: int) -> void:
	var center_x := pos.x + cup_size.x * 0.5
	_draw_model_heading(label, Vector2(center_x, pos.y - 24), accent)
	var left := pos.x + 38.0
	var right := pos.x + cup_size.x - 38.0
	var top := pos.y + 24.0
	var bottom := pos.y + cup_size.y - 74.0
	var rx := (right - left) * 0.5
	var top_ry := 24.0
	var bottom_ry := 20.0

	# Atmospheric glow behind the glass.
	for i in range(9, 0, -1):
		var grow := float(i) * 5.0
		var glow_rect := Rect2(left - grow, top - grow, right - left + grow * 2.0, bottom - top + grow * 2.0)
		draw_style_box(_panel_style(Color(accent, 0.008 * i), 30.0), glow_rect)

	# Glass body with a softly curved base.
	var body := PackedVector2Array()
	body.append(Vector2(left, top))
	body.append(Vector2(right, top))
	body.append(Vector2(right - 7, bottom))
	for i in range(25):
		var t := float(i) / 24.0
		var angle := t * PI
		body.append(Vector2(center_x + cos(angle) * (rx - 7), bottom + sin(angle) * bottom_ry))
	body.append(Vector2(left + 7, top))
	draw_colored_polygon(body, Color(0.09, 0.23, 0.35, 0.16))

	# Deep interior shading.
	draw_rect(Rect2(left + 18, top + 18, right - left - 36, bottom - top - 4), Color(0.0, 0.03, 0.075, 0.34))
	_draw_ellipse(Vector2(center_x, top), Vector2(rx, top_ry), Color(0.12, 0.42, 0.6, 0.16), true)
	_draw_ellipse(Vector2(center_x, top), Vector2(rx, top_ry), Color(0.62, 0.86, 1.0, 0.63), false, 2.2)
	_draw_ellipse(Vector2(center_x, top + 4), Vector2(rx - 11, top_ry - 7), Color(0.01, 0.035, 0.07, 0.82), true)
	_draw_ellipse(Vector2(center_x, top + 4), Vector2(rx - 11, top_ry - 7), Color(accent, 0.2), false, 1.3)

	# Glass edges, refraction lines and highlights.
	draw_line(Vector2(left, top), Vector2(left + 7, bottom), Color(0.66, 0.87, 1.0, 0.57), 2.4, true)
	draw_line(Vector2(right, top), Vector2(right - 7, bottom), Color(0.66, 0.87, 1.0, 0.57), 2.4, true)
	draw_line(Vector2(left + 11, top + 8), Vector2(left + 21, bottom - 12), Color(0.8, 0.95, 1.0, 0.18), 6.0, true)
	draw_line(Vector2(right - 16, top + 10), Vector2(right - 23, bottom - 18), Color(accent, 0.12), 4.0, true)
	# A directional studio light reflected across the curved glass.
	var reflection := PackedVector2Array([
		Vector2(left + 28, top + 32), Vector2(left + 68, top + 22),
		Vector2(left + 106, bottom - 58), Vector2(left + 62, bottom - 22)
	])
	draw_colored_polygon(reflection, Color(0.82, 0.96, 1.0, 0.075))
	draw_line(Vector2(left + 48, top + 34), Vector2(left + 82, bottom - 38), Color(0.92, 0.99, 1.0, 0.24), 3.0, true)
	draw_line(Vector2(left + 56, top + 38), Vector2(left + 91, bottom - 46), Color(0.72, 0.93, 1.0, 0.08), 13.0, true)
	_draw_ellipse(Vector2(center_x, bottom), Vector2(rx - 7, bottom_ry), Color(0.4, 0.78, 0.95, 0.34), false, 2.0)
	_draw_ellipse(Vector2(center_x, bottom + 4), Vector2(rx - 22, 12), Color(accent, 0.09), true)

	# Minimal glass base and arena-style live scoreboard.
	var pedestal_top := bottom + 40.0
	_draw_ellipse(Vector2(center_x, pedestal_top), Vector2(rx + 16, 22), Color(0.13, 0.22, 0.3, 0.9), true)
	_draw_ellipse(Vector2(center_x, pedestal_top - 2), Vector2(rx + 16, 22), Color(0.55, 0.8, 0.92, 0.3), false, 1.4)
	var summary_left := left - 4.0
	var summary_right := right + 4.0
	var show_family_strip := active_families.size() > 1
	var scoreboard := Rect2(summary_left, pedestal_top + (14.0 if show_family_strip else 20.0), summary_right - summary_left, 136.0 if show_family_strip else 92.0)
	draw_style_box(_panel_style(Color("#050b13"), 10.0, Color(accent, 0.32)), scoreboard)
	draw_rect(Rect2(scoreboard.position + Vector2(10, 8), Vector2(scoreboard.size.x - 20, 1)), Color(accent, 0.22))
	_center_text("FLIP SUCCESS", Vector2(center_x, scoreboard.position.y + 25), 10, Color(FLIP_GREEN, 0.9), 1.1)
	_center_text(_format_flip_percentage(flip_success_counts[cup_index], cup_index), Vector2(center_x, scoreboard.position.y + 69), 38, WHITE, 2.5)
	if show_family_strip:
		draw_line(Vector2(scoreboard.position.x + 10, scoreboard.position.y + 84), Vector2(scoreboard.end.x - 10, scoreboard.position.y + 84), Color(accent, 0.18), 1.0)
		var slot_width := (scoreboard.size.x - 20.0) / float(active_families.size())
		var family_counts: Dictionary = family_success_counts[cup_index]
		for index in active_families.size():
			var family := active_families[index]
			var slot_x := scoreboard.position.x + 10.0 + slot_width * (float(index) + 0.5)
			var family_percentage := "—" if not _is_model_slot_active(cup_index) else _format_success_percentage(
				int(family_counts.get(family, 0)), int(family_trial_totals.get(family, 0))
			)
			_center_text(family, Vector2(slot_x, scoreboard.position.y + 101), 10, Color(_family_color(family), 0.82), 0.6)
			_center_text(family_percentage, Vector2(slot_x, scoreboard.position.y + 119), 14, _family_color(family), 0.12)

func _draw_trial_panel() -> void:
	var center := 720.0
	var rect := Rect2(615, 184, 210, 558)
	draw_style_box(_panel_style(Color("#07101b"), 16.0, Color(0.38, 0.62, 0.76, 0.23)), rect)
	draw_rect(Rect2(rect.position + Vector2(16, 14), Vector2(rect.size.x - 32, 1)), Color(MINT, 0.22))

	_center_text("CURRENT TRIAL", Vector2(center, 222), 10, DATA_LABEL, 1.0)
	_center_text("TEST TYPE  ·  FAMILY", Vector2(center, 266), 10, Color(FLIP_GREEN, 0.9), 0.8)
	var behavior := str(current_trial.get("expected_behavior", "")).to_upper()
	var behavior_color := FLIP_GREEN if behavior == "FLIP" else HOLD_VIOLET if behavior == "HOLD" else DATA_LABEL
	var family := str(current_trial.get("family", "")).to_upper()
	if behavior.is_empty():
		_center_text("—", Vector2(center, 306), 29, DATA_LABEL, 3.2)
	else:
		_center_text(behavior, Vector2(680, 306), 22, behavior_color, 2.0)
		_center_text(family, Vector2(762, 306), 22, _family_color(family), 2.0)
	draw_line(Vector2(635, 331), Vector2(805, 331), Color(0.45, 0.7, 0.85, 0.14), 1.0)

	_center_text("EXPECTED ANSWER", Vector2(center, 371), 10, Color(FLIP_GREEN, 0.9), 0.6)
	var original_gold := str(current_trial.get("original", {}).get("answer", ""))
	var perturbed_gold := str(current_trial.get("perturbed", {}).get("answer", ""))
	var gold_text := "%s  →  %s" % [original_gold.to_upper(), perturbed_gold.to_upper()] if not original_gold.is_empty() else "—"
	_center_text(gold_text, Vector2(center, 407), 18, WHITE if not original_gold.is_empty() else DATA_LABEL, 0.9)
	draw_line(Vector2(635, 432), Vector2(805, 432), Color(0.45, 0.7, 0.85, 0.14), 1.0)
	_center_text("MODEL RESPONSES", Vector2(center, 463), 9, DATA_LABEL, 0.7)

	var table := Rect2(629, 481, 182, 211)
	draw_style_box(_panel_style(Color("#091522"), 9.0, Color(0.38, 0.62, 0.76, 0.18)), table)
	draw_rect(Rect2(table.position, Vector2(table.size.x, 39)), Color(0.18, 0.32, 0.44, 0.18))
	var model_cut := table.position.x + 82.0
	var original_cut := model_cut + 50.0
	draw_line(Vector2(model_cut, table.position.y), Vector2(model_cut, table.end.y), RULE_COLOR(), 1.0)
	draw_line(Vector2(original_cut, table.position.y), Vector2(original_cut, table.end.y), RULE_COLOR(), 1.0)
	draw_line(Vector2(table.position.x, table.position.y + 39), Vector2(table.end.x, table.position.y + 39), RULE_COLOR(), 1.0)
	draw_line(Vector2(table.position.x, table.position.y + 125), Vector2(table.end.x, table.position.y + 125), RULE_COLOR(), 1.0)
	_center_text("MODEL", Vector2(table.position.x + 41, table.position.y + 25), 9, DATA_LABEL, 0.25)
	_center_text("ORIG.", Vector2(model_cut + 25, table.position.y + 25), 8, DATA_LABEL, 0.1)
	_center_text("PERT.", Vector2(original_cut + 25, table.position.y + 25), 8, DATA_LABEL, 0.1)
	var results: Array = current_trial.get("model_results", [])
	_draw_model_result_row(results[0] if results.size() > 0 else {}, table.position.x + 41, model_cut + 25, original_cut + 25, table.position.y + 85, CYAN)
	_draw_model_result_row(results[1] if results.size() > 1 else {}, table.position.x + 41, model_cut + 25, original_cut + 25, table.position.y + 170, MINT)

func _draw_model_result_row(result: Dictionary, model_x: float, original_x: float, perturbed_x: float, y: float, accent: Color) -> void:
	if result.is_empty():
		_center_text("—", Vector2(model_x, y), 12, DATA_LABEL)
		_center_text("—", Vector2(original_x, y), 10, DATA_LABEL)
		_center_text("—", Vector2(perturbed_x, y), 10, DATA_LABEL)
		return
	var model_label := _compact_model_name(str(result.get("model_display_name", "MODEL")), 10)
	var original: Dictionary = result.get("original", {})
	var perturbed: Dictionary = result.get("perturbed", {})
	var original_text := str(original.get("parsed_answer", "—")).to_upper()
	var perturbed_text := str(perturbed.get("parsed_answer", "—")).to_upper()
	_center_text(model_label, Vector2(model_x, y), 8, accent)
	_center_text(original_text, Vector2(original_x, y), 9, MINT if bool(original.get("correct", false)) else Color("#ff6878"))
	_center_text(perturbed_text, Vector2(perturbed_x, y), 9, MINT if bool(perturbed.get("correct", false)) else Color("#ff6878"))

func RULE_COLOR() -> Color:
	return Color(0.45, 0.7, 0.85, 0.13)

func _build_physics_containers() -> void:
	# Collision walls sit just inside the visible glass. They are deliberately
	# invisible: the cup artwork remains the presentation layer.
	_build_container(164.0, 556.0, 218.0, 646.0)
	_build_container(884.0, 1276.0, 218.0, 646.0)

func _build_container(left: float, right: float, top: float, bottom: float) -> void:
	_add_static_wall(Vector2(left, top), Vector2(left + 7.0, bottom + 6.0), 14.0)
	_add_static_wall(Vector2(right, top), Vector2(right - 7.0, bottom + 6.0), 14.0)
	_add_static_box(Vector2((left + right) * 0.5, bottom + 8.0), Vector2(right - left, 20.0))

func _add_static_wall(from: Vector2, to: Vector2, thickness: float) -> void:
	var body := StaticBody2D.new()
	body.position = (from + to) * 0.5
	body.rotation = from.angle_to_point(to)
	var collision := CollisionShape2D.new()
	var shape := RectangleShape2D.new()
	shape.size = Vector2(from.distance_to(to), thickness)
	collision.shape = shape
	body.add_child(collision)
	add_child(body)

func _add_static_box(center: Vector2, dimensions: Vector2) -> void:
	var body := StaticBody2D.new()
	var collision := CollisionShape2D.new()
	var shape := RectangleShape2D.new()
	shape.size = dimensions
	collision.position = center
	collision.shape = shape
	body.add_child(collision)
	add_child(body)

func _build_playback_controls() -> void:
	play_button = Button.new()
	play_button.position = Vector2(699, 752)
	play_button.size = Vector2(42, 42)
	play_button.text = ""
	play_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	play_button.add_theme_stylebox_override("normal", _play_button_style(Color("#0a141f"), Color(0.45, 0.65, 0.78, 0.24)))
	play_button.add_theme_stylebox_override("hover", _play_button_style(Color("#101e2c"), Color(CYAN, 0.48)))
	play_button.add_theme_stylebox_override("pressed", _play_button_style(Color("#07111b"), Color(CYAN, 0.66)))
	play_button.pressed.connect(_toggle_playback_state)
	add_child(play_button)
	playback_icon = PlaybackIcon.new()
	playback_icon.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	play_button.add_child(playback_icon)

	speed_label = Label.new()
	speed_label.position = Vector2(645, 800)
	speed_label.size = Vector2(150, 16)
	speed_label.text = "SPEED 1  ·  4 SEC"
	speed_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	speed_label.add_theme_font_size_override("font_size", 8)
	speed_label.add_theme_color_override("font_color", Color(DATA_LABEL, 0.56))
	add_child(speed_label)

	speed_slider = HSlider.new()
	speed_slider.position = Vector2(650, 817)
	speed_slider.size = Vector2(140, 16)
	speed_slider.min_value = 1
	speed_slider.max_value = 6
	speed_slider.step = 1
	speed_slider.value = 1
	speed_slider.tick_count = 6
	speed_slider.ticks_on_borders = true
	speed_slider.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	speed_slider.add_theme_icon_override("grabber", _speed_grabber(Color("#66798c"), 5))
	speed_slider.add_theme_icon_override("grabber_highlight", _speed_grabber(Color("#9fb4c8"), 6))
	speed_slider.add_theme_stylebox_override("slider", _speed_track(Color("#0c1722"), 3))
	speed_slider.add_theme_stylebox_override("grabber_area", _speed_track(Color("#34495c"), 3))
	speed_slider.add_theme_stylebox_override("grabber_area_highlight", _speed_track(Color("#526b80"), 3))
	speed_slider.value_changed.connect(_on_speed_changed)
	add_child(speed_slider)

	for index in range(6):
		var tick_label := Label.new()
		tick_label.position = Vector2(643 + index * 28.0, 835)
		tick_label.size = Vector2(14, 16)
		tick_label.text = str(index + 1)
		tick_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		tick_label.add_theme_font_size_override("font_size", 8)
		tick_label.add_theme_color_override("font_color", Color(DATA_LABEL, 0.45))
		add_child(tick_label)

func _build_audio_controls() -> void:
	master_bus_index = AudioServer.get_bus_index("Master")
	mute_button = Button.new()
	mute_button.position = Vector2(1248, 864)
	mute_button.size = Vector2(34, 28)
	mute_button.text = "♪"
	mute_button.tooltip_text = "Mute sound effects"
	mute_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	mute_button.add_theme_font_size_override("font_size", 13)
	mute_button.add_theme_color_override("font_color", Color(DATA_LABEL, 0.72))
	mute_button.add_theme_stylebox_override("normal", _play_button_style(Color("#08111a"), Color(0.45, 0.65, 0.78, 0.16)))
	mute_button.add_theme_stylebox_override("hover", _play_button_style(Color("#101e2c"), Color(CYAN, 0.4)))
	mute_button.add_theme_stylebox_override("pressed", _play_button_style(Color("#07111b"), Color(CYAN, 0.58)))
	mute_button.pressed.connect(_toggle_audio_mute)
	add_child(mute_button)

	volume_slider = HSlider.new()
	volume_slider.position = Vector2(1290, 869)
	volume_slider.size = Vector2(98, 18)
	volume_slider.min_value = 0.0
	volume_slider.max_value = 1.0
	volume_slider.step = 0.01
	volume_slider.value = db_to_linear(AudioServer.get_bus_volume_db(master_bus_index))
	volume_slider.tooltip_text = "Sound effects volume"
	volume_slider.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	volume_slider.add_theme_icon_override("grabber", _speed_grabber(Color("#71869a"), 4))
	volume_slider.add_theme_icon_override("grabber_highlight", _speed_grabber(Color("#b8cada"), 5))
	volume_slider.add_theme_stylebox_override("slider", _speed_track(Color("#0a141e"), 2))
	volume_slider.add_theme_stylebox_override("grabber_area", _speed_track(Color("#31465a"), 2))
	volume_slider.add_theme_stylebox_override("grabber_area_highlight", _speed_track(Color("#526b80"), 2))
	volume_slider.value_changed.connect(_on_volume_changed)
	add_child(volume_slider)
	_update_audio_control()

func _build_graph_summary_controls() -> void:
	graph_summary_button = Button.new()
	graph_summary_button.position = Vector2(630, 861)
	graph_summary_button.size = Vector2(180, 30)
	graph_summary_button.text = "GRAPH SUMMARY"
	graph_summary_button.tooltip_text = "View family results as a bar chart or line graph"
	graph_summary_button.disabled = true
	graph_summary_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	graph_summary_button.add_theme_font_size_override("font_size", 9)
	graph_summary_button.add_theme_color_override("font_color", Color(DATA_LABEL, 0.82))
	graph_summary_button.add_theme_stylebox_override("normal", _play_button_style(Color("#08111a"), Color(0.45, 0.65, 0.78, 0.18)))
	graph_summary_button.add_theme_stylebox_override("hover", _play_button_style(Color("#101e2c"), Color(CYAN, 0.44)))
	graph_summary_button.add_theme_stylebox_override("pressed", _play_button_style(Color("#07111b"), Color(CYAN, 0.62)))
	graph_summary_button.pressed.connect(_open_graph_summary)
	add_child(graph_summary_button)

	graph_summary_overlay = GraphSummaryOverlay.new()
	add_child(graph_summary_overlay)

func _open_graph_summary() -> void:
	graph_summary_overlay.open()

func _on_volume_changed(value: float) -> void:
	if value <= 0.001:
		AudioServer.set_bus_mute(master_bus_index, true)
	else:
		AudioServer.set_bus_volume_db(master_bus_index, linear_to_db(value))
		AudioServer.set_bus_mute(master_bus_index, false)
	_update_audio_control()

func _toggle_audio_mute() -> void:
	AudioServer.set_bus_mute(master_bus_index, not AudioServer.is_bus_mute(master_bus_index))
	_update_audio_control()

func _update_audio_control() -> void:
	if mute_button == null:
		return
	var muted := AudioServer.is_bus_mute(master_bus_index)
	mute_button.text = "×" if muted else "♪"
	mute_button.tooltip_text = "Restore sound effects" if muted else "Mute sound effects"
	mute_button.add_theme_color_override("font_color", Color("#ff6878") if muted else Color(DATA_LABEL, 0.72))

func _toggle_playback_state() -> void:
	if trial_queue.is_empty() or trial_cursor >= trial_queue.size():
		return
	is_playing = not is_playing
	playback_icon.set_paused(is_playing)
	if is_playing:
		playback_elapsed = 0.0
		_advance_trial()

func _on_speed_changed(value: float) -> void:
	var level := int(round(value))
	playback_interval_seconds = float(SPEED_INTERVALS[level - 1])
	speed_label.text = "SPEED %d  ·  %s SEC" % [level, str(playback_interval_seconds)]

func _play_button_style(fill: Color, border: Color) -> StyleBoxFlat:
	var style := _panel_style(fill, 21.0, border)
	style.shadow_color = Color(0, 0, 0, 0.22)
	style.shadow_size = 3
	style.content_margin_top = 3
	style.content_margin_bottom = 3
	return style

func load_experiment(trials: Array, metadata: Dictionary) -> void:
	_reset_experiment_state()
	trial_queue = trials
	gem_size_scale = 1.0 if trials.size() <= 100 else sqrt(100.0 / float(trials.size()))
	for trial in trials:
		var family := str(trial.get("family", ""))
		if not family.is_empty() and not active_families.has(family):
			active_families.append(family)
		if not family.is_empty():
			family_trial_totals[family] = int(family_trial_totals.get(family, 0)) + 1
	active_families.sort()
	experiment_title = str(metadata.get("title", "PERTURBATION TEST"))
	experiment_complexity = str(metadata.get("complexity", ""))
	var names: Array = metadata.get("model_names", [])
	if names.size() >= 2:
		model_display_names = [_display_model_name(str(names[0])), _display_model_name(str(names[1]))]
	graph_summary_overlay.configure(_build_graph_summary_data(trials))
	graph_summary_button.disabled = trials.is_empty()
	play_button.disabled = true
	_enable_play_after_load()
	queue_redraw()

func _build_graph_summary_data(trials: Array) -> Dictionary:
	var levels: Array[String] = []
	var families: Array[String] = []
	var values: Dictionary = {}
	for trial in trials:
		var ext: Dictionary = trial.get("ext", {})
		var level := str(ext.get("x-demo-level-label", ""))
		var family := str(trial.get("family", ""))
		if level.is_empty() or family.is_empty():
			continue
		if not levels.has(level):
			levels.append(level)
		if not families.has(family):
			families.append(family)
		if not values.has(level):
			values[level] = {}
		var level_values: Dictionary = values[level]
		if not level_values.has(family):
			level_values[family] = [
				{"success": 0, "total": 0},
				{"success": 0, "total": 0},
			]
		var family_values: Array = level_values[family]
		var results: Array = trial.get("model_results", [])
		for model_index in range(mini(2, results.size())):
			if results[model_index].is_empty():
				continue
			var bucket: Dictionary = family_values[model_index]
			bucket["total"] = int(bucket.get("total", 0)) + 1
			if bool(results[model_index].get("strict_flip_success", false)):
				bucket["success"] = int(bucket.get("success", 0)) + 1
	levels.sort_custom(func(a, b): return a.trim_prefix("L").to_int() < b.trim_prefix("L").to_int())
	families.sort()
	return {
		"levels": levels,
		"families": families,
		"model_names": model_display_names.duplicate(),
		"values": values,
	}

func _enable_play_after_load() -> void:
	await get_tree().create_timer(0.18).timeout
	if is_instance_valid(play_button):
		play_button.disabled = false

func _reset_experiment_state() -> void:
	experiment_generation += 1
	is_playing = false
	playback_icon.set_paused(false)
	trial_queue = []
	trial_cursor = 0
	playback_elapsed = 0.0
	current_trial = {}
	flip_success_counts = [0, 0]
	hold_success_counts = [0, 0]
	run_flip_success = [0, 0]
	run_hold_success = [0, 0]
	run_failures = [0, 0]
	active_families = []
	family_success_counts = [{}, {}]
	family_trial_totals = {}
	percentage_decimals_active = false
	if graph_summary_button != null:
		graph_summary_button.disabled = true
	if graph_summary_overlay != null:
		graph_summary_overlay.hide()
	speed_slider.value = 1
	playback_interval_seconds = 4.0
	gem_size_scale = 1.0
	speed_label.text = "SPEED 1  ·  4 SEC"
	for node in get_tree().get_nodes_in_group("experiment_transient"):
		if is_instance_valid(node):
			node.queue_free()
	queue_redraw()

func _advance_trial() -> void:
	if trial_cursor >= trial_queue.size():
		_finish_experiment()
		return
	current_trial = trial_queue[trial_cursor]
	trial_cursor += 1
	trial_displayed.emit(current_trial, trial_cursor, trial_queue.size())
	var behavior := str(current_trial.get("expected_behavior", "flip"))
	var family := str(current_trial.get("family", ""))
	var results: Array = current_trial.get("model_results", [])
	var drop_requests: Array[Dictionary] = []
	for cup_index in range(min(2, results.size())):
		var result: Dictionary = results[cup_index]
		if result.is_empty():
			continue
		var success := bool(result.get("strict_flip_success", false)) if behavior == "flip" else bool(result.get("hold_success", false))
		if success and behavior == "flip":
			run_flip_success[cup_index] += 1
		elif success:
			run_hold_success[cup_index] += 1
		else:
			run_failures[cup_index] += 1
		drop_requests.append({"cup_index": cup_index, "behavior": behavior, "family": family, "failed": not success})
	_drop_trial_gems_staggered(drop_requests, experiment_generation)
	queue_redraw()
	if trial_cursor >= trial_queue.size():
		_finish_experiment()

func _drop_trial_gems_staggered(drop_requests: Array[Dictionary], generation: int) -> void:
	if drop_requests.is_empty():
		return
	if drop_requests.size() > 1 and rng.randf() < 0.5:
		drop_requests.reverse()
	var first: Dictionary = drop_requests[0]
	_drop_gemstone(int(first.cup_index), str(first.behavior), bool(first.failed), str(first.family))
	if drop_requests.size() < 2:
		return
	await get_tree().create_timer(rng.randf_range(0.25, 0.35)).timeout
	if generation != experiment_generation:
		return
	var second: Dictionary = drop_requests[1]
	_drop_gemstone(int(second.cup_index), str(second.behavior), bool(second.failed), str(second.family))

func _finish_experiment() -> void:
	if not is_playing and trial_cursor < trial_queue.size():
		return
	is_playing = false
	playback_icon.set_paused(false)
	experiment_completed.emit({
		"total": trial_queue.size(),
		"model_names": model_display_names.duplicate(),
		"flip_success": run_flip_success.duplicate(),
		"hold_success": run_hold_success.duplicate(),
		"failures": run_failures.duplicate()
	})
	queue_redraw()

func _compact_model_name(value: String, max_length: int) -> String:
	var upper := _display_model_name(value)
	if upper.length() > max_length:
		return upper.left(max_length - 1) + "…"
	return upper

func _display_model_name(value: String) -> String:
	var upper := value.to_upper()
	if "VANILLA GPT-2" in upper:
		return "VANILLA GPT-2"
	if "SOPHONTIC" in upper:
		return "SOPHONTIC 124M"
	return upper

func _format_flip_percentage(successes: int, cup_index: int) -> String:
	if trial_queue.is_empty() or not _is_model_slot_active(cup_index):
		return "—"
	return _format_success_percentage(successes, trial_queue.size())

func _is_model_slot_active(cup_index: int) -> bool:
	return cup_index >= 0 and cup_index < model_display_names.size() and model_display_names[cup_index] != "NONE"

func _format_success_percentage(successes: int, total: int) -> String:
	if total <= 0:
		return "—"
	var percentage := float(successes) * 100.0 / float(total)
	if percentage_decimals_active or not is_equal_approx(percentage, roundf(percentage)):
		return "%.1f%%" % percentage
	return "%d%%" % roundi(percentage)

func _update_percentage_precision() -> void:
	if percentage_decimals_active or trial_queue.is_empty():
		return
	for successes in flip_success_counts:
		if _percentage_needs_decimal(int(successes), trial_queue.size()):
			percentage_decimals_active = true
			return
	for cup_counts in family_success_counts:
		var counts: Dictionary = cup_counts
		for family in active_families:
			if _percentage_needs_decimal(int(counts.get(family, 0)), int(family_trial_totals.get(family, 0))):
				percentage_decimals_active = true
				return

func _percentage_needs_decimal(successes: int, total: int) -> bool:
	if total <= 0:
		return false
	var percentage := float(successes) * 100.0 / float(total)
	return not is_equal_approx(percentage, roundf(percentage))

func _draw_model_heading(text: String, center: Vector2, color: Color) -> void:
	const FONT_SIZE := 18
	const TRACKING := 1.6
	const MAX_WIDTH := 410.0
	if text == "SOPHONTIC 124M":
		_center_text(text, center + Vector2(0, -11), FONT_SIZE, color, TRACKING)
		_center_text("GEOMETRIC REASONER", center + Vector2(0, 11), FONT_SIZE, color, TRACKING)
		return
	if _tracked_text_width(text, FONT_SIZE, TRACKING) <= MAX_WIDTH:
		_center_text(text, center, FONT_SIZE, color, TRACKING)
		return
	var words := text.split(" ", false)
	if words.size() < 2:
		_center_text(text, center, FONT_SIZE, color, TRACKING)
		return
	var best_split := 1
	var best_difference := INF
	for split_index in range(1, words.size()):
		var first := " ".join(words.slice(0, split_index))
		var second := " ".join(words.slice(split_index))
		var difference := absf(_tracked_text_width(first, FONT_SIZE, TRACKING) - _tracked_text_width(second, FONT_SIZE, TRACKING))
		if difference < best_difference:
			best_difference = difference
			best_split = split_index
	_center_text(" ".join(words.slice(0, best_split)), center + Vector2(0, -11), FONT_SIZE, color, TRACKING)
	_center_text(" ".join(words.slice(best_split)), center + Vector2(0, 11), FONT_SIZE, color, TRACKING)

func _tracked_text_width(text: String, font_size: int, tracking: float) -> float:
	return font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x + float(maxi(0, text.length() - 1)) * tracking

func _family_color(family: String) -> Color:
	match family.to_upper():
		"C1": return Color("#25cfff")
		"C2": return Color("#35e0a1")
		"C4": return Color("#9868ff")
		"D1": return Color("#f4c95d")
		"D2": return Color("#ff8a3d")
		"D3": return Color("#f05bd8")
		_: return DATA_LABEL

func _speed_track(color: Color, radius: int) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = color
	style.set_corner_radius_all(radius)
	style.content_margin_top = 3
	style.content_margin_bottom = 3
	return style

func _speed_grabber(color: Color, radius: int) -> GradientTexture2D:
	var gradient := Gradient.new()
	gradient.colors = PackedColorArray([color, color])
	var texture := GradientTexture2D.new()
	texture.gradient = gradient
	texture.width = radius * 2
	texture.height = radius * 2
	texture.fill = GradientTexture2D.FILL_RADIAL
	texture.fill_from = Vector2(0.5, 0.5)
	texture.fill_to = Vector2(1.0, 0.5)
	return texture

func _drop_gemstone(cup_index: int, gem_kind: String = "random", failed: bool = false, family: String = "") -> void:
	var gem := Gemstone.new()
	var center_x := 360.0 if cup_index == 0 else 1080.0
	gem.position = Vector2(center_x + rng.randf_range(-115.0, 115.0), 158.0)
	gem.rotation = rng.randf_range(-PI, PI)
	gem.linear_velocity = Vector2(rng.randf_range(-28.0, 28.0), rng.randf_range(5.0, 30.0))
	gem.angular_velocity = rng.randf_range(-2.8, 2.8)
	if gem_kind == "flip" and not family.is_empty():
		gem.configure_family(rng, family)
	elif gem_kind == "flip":
		gem.configure_flip(rng)
	elif gem_kind == "hold":
		gem.configure_hold(rng)
	else:
		gem.configure(rng)
	gem.apply_size_scale(gem_size_scale)
	if gem_kind == "flip" or gem_kind == "hold":
		gem.set_trial_result(gem_kind, not failed)
		gem.result_landed.connect(_on_result_landed.bind(cup_index, family))
	if failed:
		gem.arm_failure()
	add_child(gem)

func _on_result_landed(kind: String, success: bool, cup_index: int, family: String) -> void:
	if not success:
		return
	if kind == "flip":
		flip_success_counts[cup_index] += 1
		if not family.is_empty():
			var counts: Dictionary = family_success_counts[cup_index]
			counts[family] = int(counts.get(family, 0)) + 1
	elif kind == "hold":
		hold_success_counts[cup_index] += 1
	_update_percentage_precision()
	queue_redraw()

func _draw_ellipse(center: Vector2, radius: Vector2, color: Color, filled: bool, width: float = 1.0) -> void:
	var points := PackedVector2Array()
	for i in range(65):
		var angle := TAU * float(i) / 64.0
		points.append(center + Vector2(cos(angle) * radius.x, sin(angle) * radius.y))
	if filled:
		draw_colored_polygon(points, color)
	else:
		draw_polyline(points, color, width, true)

func _panel_style(fill: Color, radius: float, border: Color = Color.TRANSPARENT) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = fill
	style.border_color = border
	style.set_border_width_all(1)
	style.set_corner_radius_all(int(radius))
	return style

func _center_text(text: String, center: Vector2, font_size: int, color: Color, tracking: float = 0.0) -> void:
	var text_width: float = font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x + float(max(0, text.length() - 1)) * tracking
	var x: float = center.x - text_width * 0.5
	if tracking <= 0.0:
		draw_string(font, Vector2(x, center.y), text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, color)
		return
	for character in text:
		draw_string(font, Vector2(x, center.y), character, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, color)
		x += font.get_string_size(character, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x + tracking
