extends Control

const ArenaShell = preload("res://main.tscn")
const ExperimentPacketLoader = preload("res://scripts/experiment_packet_loader.gd")
const INK := Color("#03070d")
const WHITE := Color("#eef4ff")
const MUTED := Color("#8290a5")
const CYAN := Color("#5de3ff")
const VIOLET := Color("#9868ff")
const GREEN := Color("#35e0a1")
const RED := Color("#ff5d70")

var enter_button: Button
var select_folder_button: Button
var status_label: Label
var selected_folder_label: Label
var folder_dialog: FileDialog
var selected_data_folder := ""
var launching := false

func _ready() -> void:
	resized.connect(queue_redraw)
	_build_interface()
	queue_redraw()

func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), INK)
	var center := size * 0.5
	for index in range(12, 0, -1):
		var radius := 110.0 + float(index) * 44.0
		var alpha := 0.0025 * float(13 - index)
		draw_circle(center + Vector2(-170, -55), radius, Color(VIOLET, alpha))
		draw_circle(center + Vector2(190, 30), radius * 0.82, Color(CYAN, alpha * 0.72))
	for x in range(0, int(size.x) + 1, 120):
		draw_line(Vector2(x, 0), Vector2(x, size.y), Color(CYAN, 0.012), 1.0)
	for y in range(0, int(size.y) + 1, 120):
		draw_line(Vector2(0, y), Vector2(size.x, y), Color(CYAN, 0.012), 1.0)
	draw_line(Vector2(center.x - 310, center.y + 94), Vector2(center.x + 310, center.y + 94), Color(CYAN, 0.16), 1.0)

func _build_interface() -> void:
	var brand := _label("SOPHONTIC", 17, VIOLET)
	brand.position = Vector2(0, 218)
	brand.size = Vector2(size.x, 30)
	brand.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	add_child(brand)

	var title := _label("PERTURBATION ARENA", 48, WHITE)
	title.position = Vector2(0, 266)
	title.size = Vector2(size.x, 66)
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	add_child(title)

	var version := _label("VERSION 2.1", 14, CYAN)
	version.position = Vector2(0, 340)
	version.size = Vector2(size.x, 24)
	version.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	add_child(version)

	var subtitle := _label("VISUAL DEMONSTRATION OF CONTROLLED EXPERIMENTAL DATA", 12, MUTED)
	subtitle.position = Vector2(0, 405)
	subtitle.size = Vector2(size.x, 26)
	subtitle.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	add_child(subtitle)

	select_folder_button = Button.new()
	select_folder_button.position = Vector2(size.x * 0.5 - 180, 492)
	select_folder_button.size = Vector2(360, 58)
	select_folder_button.text = "SELECT EXPERIMENTAL DATA FOLDER"
	select_folder_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	select_folder_button.add_theme_font_size_override("font_size", 13)
	select_folder_button.add_theme_color_override("font_color", WHITE)
	select_folder_button.add_theme_stylebox_override("normal", _button_style(Color("#111b29"), Color(CYAN, 0.55)))
	select_folder_button.add_theme_stylebox_override("hover", _button_style(Color("#17283a"), CYAN))
	select_folder_button.add_theme_stylebox_override("pressed", _button_style(Color("#0b1420"), CYAN))
	select_folder_button.pressed.connect(_open_folder_dialog)
	add_child(select_folder_button)

	selected_folder_label = _label("NO DATA FOLDER SELECTED", 9, MUTED)
	selected_folder_label.position = Vector2(size.x * 0.5 - 320, 558)
	selected_folder_label.size = Vector2(640, 22)
	selected_folder_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	selected_folder_label.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	add_child(selected_folder_label)

	enter_button = Button.new()
	enter_button.position = Vector2(size.x * 0.5 - 180, 596)
	enter_button.size = Vector2(360, 68)
	enter_button.text = "ENTER EXPERIMENT ARENA"
	enter_button.disabled = true
	enter_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	enter_button.add_theme_font_size_override("font_size", 14)
	enter_button.add_theme_color_override("font_color", INK)
	enter_button.add_theme_stylebox_override("normal", _button_style(CYAN, CYAN))
	enter_button.add_theme_stylebox_override("hover", _button_style(Color("#91efff"), WHITE))
	enter_button.add_theme_stylebox_override("pressed", _button_style(Color("#42cce8"), CYAN))
	enter_button.pressed.connect(_enter_arena)
	add_child(enter_button)

	status_label = _label("SELECT THE EXPERIMENTAL DATA FOLDER TO CONTINUE", 10, Color(MUTED, 0.8))
	status_label.position = Vector2(0, 686)
	status_label.size = Vector2(size.x, 22)
	status_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	add_child(status_label)

	folder_dialog = FileDialog.new()
	folder_dialog.file_mode = FileDialog.FILE_MODE_OPEN_DIR
	folder_dialog.access = FileDialog.ACCESS_FILESYSTEM
	folder_dialog.use_native_dialog = true
	folder_dialog.title = "Select Experimental Data Folder"
	folder_dialog.dir_selected.connect(_on_data_folder_selected)
	add_child(folder_dialog)

	var footer := _label("MINIBENCH  ·  STRICT PAIRED PERTURBATION EVALUATION", 9, Color(MUTED, 0.52))
	footer.position = Vector2(0, size.y - 64)
	footer.size = Vector2(size.x, 20)
	footer.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	add_child(footer)

func _enter_arena() -> void:
	if launching or selected_data_folder.is_empty():
		return
	launching = true
	enter_button.disabled = true
	enter_button.text = "PREPARING ARENA"
	status_label.text = "VALIDATING EXPERIMENT DATA…"
	status_label.add_theme_color_override("font_color", CYAN)
	await get_tree().process_frame
	await get_tree().process_frame
	var arena: Control = ArenaShell.instantiate()
	arena.packet_root = selected_data_folder
	arena.modulate.a = 0.0
	get_parent().add_child(arena)
	var tween := create_tween().set_parallel(true)
	tween.tween_property(arena, "modulate:a", 1.0, 0.42)
	tween.tween_property(self, "modulate:a", 0.0, 0.3)
	await tween.finished
	queue_free()

func _open_folder_dialog() -> void:
	folder_dialog.current_dir = OS.get_system_dir(OS.SYSTEM_DIR_DESKTOP)
	folder_dialog.popup_centered_ratio(0.72)

func _on_data_folder_selected(folder_path: String) -> void:
	status_label.text = "VALIDATING EXPERIMENTAL DATA…"
	status_label.add_theme_color_override("font_color", CYAN)
	var catalog := ExperimentPacketLoader.load_catalog(folder_path)
	if not bool(catalog.get("ok", false)):
		selected_data_folder = ""
		enter_button.disabled = true
		selected_folder_label.text = folder_path
		selected_folder_label.add_theme_color_override("font_color", RED)
		status_label.text = "EXPERIMENTAL DATA VALIDATION FAILED"
		status_label.tooltip_text = "\n".join(catalog.get("errors", []))
		status_label.add_theme_color_override("font_color", RED)
		return
	selected_data_folder = folder_path
	selected_folder_label.text = folder_path
	selected_folder_label.add_theme_color_override("font_color", WHITE)
	enter_button.disabled = false
	status_label.tooltip_text = "Packets identified from their internal manifests"
	status_label.text = "EXPERIMENTAL DATA READY"
	status_label.add_theme_color_override("font_color", GREEN)

func _label(value: String, font_size: int, color: Color) -> Label:
	var label := Label.new()
	label.text = value
	label.add_theme_font_size_override("font_size", font_size)
	label.add_theme_color_override("font_color", color)
	return label

func _button_style(fill: Color, border: Color) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = fill
	style.border_color = border
	style.set_border_width_all(1)
	style.set_corner_radius_all(12)
	style.shadow_color = Color(0, 0, 0, 0.38)
	style.shadow_size = 8
	style.content_margin_left = 22
	style.content_margin_right = 22
	style.content_margin_top = 14
	style.content_margin_bottom = 14
	return style
