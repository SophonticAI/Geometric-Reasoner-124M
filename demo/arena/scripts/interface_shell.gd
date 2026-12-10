extends Control

const ArenaScene = preload("res://arena.tscn")
const ExperimentPacketLoader = preload("res://scripts/experiment_packet_loader.gd")
const PANEL_WIDTH := 480.0
const ARENA_SIZE := Vector2(1440, 900)
const OPEN_ARENA_POSITION := Vector2(480, 90)
const CLOSED_ARENA_POSITION := Vector2(96, 0)
const CLOSED_ARENA_SCALE := 1.2
const INK := Color("#03070d")
const PANEL := Color("#070d16")
const PANEL_RAISED := Color("#0a1320")
const WHITE := Color("#eef4ff")
const MUTED := Color("#9cabc0")
const CYAN := Color("#5de3ff")
const GREEN := Color("#35e0a1")
const VIOLET := Color("#9868ff")
const GOLD := Color("#f4c95d")
const RED := Color("#ff5d70")
const RULE := Color(0.38, 0.58, 0.72, 0.22)
const JAR_VISUAL_CAPACITY := 100

var packet_root := ""

var panel_open := true
var panel_progress := 1.0
var panel_root: Panel
var arena_container: SubViewportContainer
var arena_root: Control
var toggle_button: Button
var load_experiment_button: Button
var modal_root: ColorRect
var type_selector: OptionButton
var left_model_selector: OptionButton
var right_model_selector: OptionButton
var level_selector: MenuButton
var family_selector: MenuButton
var selected_levels: Array[String] = []
var selected_families: Array[String] = []
var trial_count_label: Label
var trial_breakdown_label: Label
var capacity_label: Label
var capacity_bar: ProgressBar
var selected_experiment_label: Label
var comparison_status_label: Label
var experiment_counts := {}
var available_levels: Array[String] = []
var available_families: Array[String] = []
var pair_status_label: Label
var original_prompt_box: RichTextLabel
var perturbed_prompt_box: RichTextLabel
var original_question_label: Label
var perturbed_question_label: Label
var original_gold_label: Label
var perturbed_gold_label: Label
var log_box: RichTextLabel
var export_log_button: Button
var export_log_dialog: FileDialog
var loaded_packet: Dictionary = {}
var loaded_catalog: Dictionary = {}
var experiment_rng := RandomNumberGenerator.new()

func _ready() -> void:
	experiment_rng.randomize()
	if "--panel-closed" in OS.get_cmdline_user_args():
		panel_open = false
		panel_progress = 0.0
	_build_arena_viewport()
	loaded_catalog = ExperimentPacketLoader.load_catalog(packet_root)
	_index_curriculum()
	_build_data_panel()
	_show_initial_catalog_validation()
	_build_toggle()
	_build_experiment_window()
	queue_redraw()

func _show_initial_catalog_validation() -> void:
	if not bool(loaded_catalog.get("ok", false)):
		pair_status_label.text = "EXPERIMENT DATA VALIDATION FAILED"
		pair_status_label.add_theme_color_override("font_color", RED)
		_append_log("[color=#ff5d70][b]PACKET VALIDATION FAILED[/b][/color]")
		for error in loaded_catalog.get("errors", []):
			_append_log("[color=#ff5d70]✕[/color] " + str(error))
		return
	var model_ids: Array = loaded_catalog.get("model_ids", [])
	pair_status_label.text = "DATA VALIDATED  ·  %d MODELS READY" % model_ids.size()
	pair_status_label.add_theme_color_override("font_color", GREEN)
	_append_log("[color=#5de3ff][b]EXPERIMENT DATA VALIDATED[/b][/color]")
	for message in loaded_catalog.get("messages", []):
		_append_log("[color=#35e0a1]✓[/color] " + str(message))
	_append_log("")
	_append_log("[color=#eef4ff][b]READY[/b][/color]  Choose models, levels, and task families with LOAD EXPERIMENT.")
	_scroll_log_to_bottom()

func _process(delta: float) -> void:
	var target := 1.0 if panel_open else 0.0
	panel_progress = move_toward(panel_progress, target, delta * 4.8)
	var eased := 1.0 - pow(1.0 - panel_progress, 3.0)
	panel_root.position.x = lerp(-PANEL_WIDTH, 0.0, eased)
	arena_container.position = CLOSED_ARENA_POSITION.lerp(OPEN_ARENA_POSITION, eased)
	var arena_scale: float = lerp(CLOSED_ARENA_SCALE, 1.0, eased)
	arena_container.scale = Vector2.ONE * arena_scale
	toggle_button.position.x = lerp(14.0, PANEL_WIDTH - 42.0, eased)
	toggle_button.text = "‹" if panel_open else "›"
	queue_redraw()

func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), INK)
	var divider_x := panel_root.position.x + PANEL_WIDTH
	draw_line(Vector2(divider_x, 0), Vector2(divider_x, size.y), Color(CYAN, 0.18 * panel_progress), 1.0)

func _build_arena_viewport() -> void:
	arena_container = SubViewportContainer.new()
	arena_container.position = OPEN_ARENA_POSITION
	arena_container.size = ARENA_SIZE
	arena_container.stretch = true
	var viewport := SubViewport.new()
	viewport.size = Vector2i(1440, 900)
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	viewport.handle_input_locally = true
	viewport.audio_listener_enable_2d = true
	arena_root = ArenaScene.instantiate()
	arena_root.trial_displayed.connect(_on_trial_displayed)
	arena_root.experiment_completed.connect(_on_experiment_completed)
	viewport.add_child(arena_root)
	arena_container.add_child(viewport)
	add_child(arena_container)

func _build_data_panel() -> void:
	panel_root = Panel.new()
	panel_root.position = Vector2.ZERO
	panel_root.size = Vector2(PANEL_WIDTH, 1080)
	panel_root.add_theme_stylebox_override("panel", _style(PANEL, 0, Color(CYAN, 0.15)))
	add_child(panel_root)
	_build_result_legend()
	_add_label(panel_root, "PUZZLE INSPECTOR", Vector2(18, 68), Vector2(270, 25), 16, WHITE)
	pair_status_label = _add_label(panel_root, "NO EXPERIMENT LOADED", Vector2(18, 96), Vector2(280, 18), 9, MUTED)
	load_experiment_button = Button.new()
	load_experiment_button.position = Vector2(312, 68)
	load_experiment_button.size = Vector2(154, 48)
	load_experiment_button.text = "LOAD EXPERIMENT"
	load_experiment_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	load_experiment_button.add_theme_font_size_override("font_size", 10)
	load_experiment_button.add_theme_color_override("font_color", INK)
	load_experiment_button.add_theme_stylebox_override("normal", _style(CYAN, 8, CYAN))
	load_experiment_button.add_theme_stylebox_override("hover", _style(Color("#8cecff"), 8, WHITE))
	load_experiment_button.pressed.connect(_open_experiment_window)
	panel_root.add_child(load_experiment_button)
	_add_label(panel_root, "ORIGINAL", Vector2(18, 126), Vector2(214, 20), 10, CYAN)
	_add_label(panel_root, "PERTURBED", Vector2(248, 126), Vector2(214, 20), 10, GREEN)

	original_prompt_box = _prompt_box(Vector2(14, 150), Vector2(222, 350))
	original_prompt_box.text = ""
	panel_root.add_child(original_prompt_box)
	perturbed_prompt_box = _prompt_box(Vector2(244, 150), Vector2(222, 350))
	perturbed_prompt_box.text = ""
	panel_root.add_child(perturbed_prompt_box)

	var original_question := _build_question_block(Vector2(14, 508), "ORIGINAL QUESTION", "", "", CYAN)
	original_question_label = original_question.question
	original_gold_label = original_question.gold
	var perturbed_question := _build_question_block(Vector2(244, 508), "PERTURBED QUESTION", "", "", GREEN)
	perturbed_question_label = perturbed_question.question
	perturbed_gold_label = perturbed_question.gold
	_add_label(panel_root, "VALIDATION + TRIAL LOG", Vector2(18, 629), Vector2(350, 22), 11, WHITE)

	log_box = RichTextLabel.new()
	log_box.position = Vector2(14, 657)
	log_box.size = Vector2(452, 354)
	log_box.bbcode_enabled = true
	log_box.scroll_active = true
	log_box.fit_content = false
	log_box.add_theme_font_size_override("normal_font_size", 10)
	log_box.add_theme_color_override("default_color", Color("#bbc7d7"))
	log_box.add_theme_constant_override("line_separation", 3)
	log_box.add_theme_stylebox_override("normal", _style(PANEL_RAISED, 10, RULE))
	log_box.text = ""
	panel_root.add_child(log_box)

	export_log_button = Button.new()
	export_log_button.position = Vector2(306, 1018)
	export_log_button.size = Vector2(160, 44)
	export_log_button.text = "EXPORT LOG  .MD"
	export_log_button.tooltip_text = "Save this completed experiment log as Markdown"
	export_log_button.visible = false
	export_log_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	export_log_button.add_theme_font_size_override("font_size", 10)
	export_log_button.add_theme_color_override("font_color", WHITE)
	export_log_button.add_theme_stylebox_override("normal", _style(PANEL_RAISED, 8, Color(CYAN, 0.38)))
	export_log_button.add_theme_stylebox_override("hover", _style(Color("#102235"), 8, CYAN))
	export_log_button.add_theme_stylebox_override("pressed", _style(Color("#07111b"), 8, Color(CYAN, 0.7)))
	export_log_button.pressed.connect(_open_export_log_dialog)
	panel_root.add_child(export_log_button)

	export_log_dialog = FileDialog.new()
	export_log_dialog.file_mode = FileDialog.FILE_MODE_SAVE_FILE
	export_log_dialog.access = FileDialog.ACCESS_FILESYSTEM
	export_log_dialog.use_native_dialog = true
	export_log_dialog.title = "Export Experiment Log"
	export_log_dialog.filters = PackedStringArray(["*.md ; Markdown Files"])
	export_log_dialog.file_selected.connect(_export_log_to_file)
	add_child(export_log_dialog)

func _index_curriculum() -> void:
	for record in loaded_catalog.get("curriculum", []):
		var ext: Dictionary = record.get("ext", {})
		var level := str(ext.get("x-demo-level-label", ""))
		var family := str(record.get("family", ""))
		var behavior := str(record.get("expected_behavior", ""))
		if level.is_empty() or family.is_empty() or behavior.is_empty():
			continue
		if not available_levels.has(level):
			available_levels.append(level)
		if not available_families.has(family):
			available_families.append(family)
		var key := "%s|%s|%s" % [level, family, behavior]
		experiment_counts[key] = int(experiment_counts.get(key, 0)) + 1

func _build_experiment_window() -> void:
	modal_root = ColorRect.new()
	modal_root.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	modal_root.color = Color(0.005, 0.01, 0.018, 0.88)
	modal_root.mouse_filter = Control.MOUSE_FILTER_STOP
	modal_root.visible = false
	add_child(modal_root)

	var card := Panel.new()
	card.position = Vector2(455, 50)
	card.size = Vector2(1010, 980)
	card.add_theme_stylebox_override("panel", _style(Color("#08121d"), 18, Color(CYAN, 0.5)))
	modal_root.add_child(card)
	var modal_muted := Color("#c9d4e2")
	_add_label(card, "LOAD EXPERIMENT", Vector2(48, 30), Vector2(600, 44), 31, WHITE)
	_add_label(card, "Choose one or two models, then select the available difficulty levels and task families.", Vector2(48, 78), Vector2(900, 28), 14, modal_muted)
	_add_label(card, "CORRECTED MINIBENCH  ·  VERIFIED SHARED CURRICULUM", Vector2(48, 112), Vector2(800, 22), 11, CYAN)

	var model_ids: Array = loaded_catalog.get("model_ids", [])
	var model_names: Dictionary = loaded_catalog.get("model_names", {})
	var model_groups: Dictionary = loaded_catalog.get("model_groups", {})
	var model_options: Array[String] = ["None"]
	for model_id in model_ids:
		var group_label := "LOCAL" if model_groups.get(model_id) == "local" else "API"
		model_options.append("%s  ·  %s" % [group_label, str(model_names.get(model_id, model_id))])
	left_model_selector = _build_selector(card, "LEFT JAR MODEL", Vector2(48, 150), model_options, modal_muted)
	right_model_selector = _build_selector(card, "RIGHT JAR MODEL", Vector2(532, 150), model_options, modal_muted)
	left_model_selector.set_item_metadata(0, "")
	right_model_selector.set_item_metadata(0, "")
	for index in model_ids.size():
		left_model_selector.set_item_metadata(index + 1, model_ids[index])
		right_model_selector.set_item_metadata(index + 1, model_ids[index])
	if not model_ids.is_empty():
		left_model_selector.select(1)
	if model_ids.size() > 1:
		right_model_selector.select(2)
	left_model_selector.item_selected.connect(func(_index: int): _on_model_selection_changed())
	right_model_selector.item_selected.connect(func(_index: int): _on_model_selection_changed())

	level_selector = _build_multi_selector(card, "DIFFICULTY LEVELS", Vector2(48, 272), available_levels, "level", modal_muted)
	family_selector = _build_multi_selector(card, "TASK FAMILIES", Vector2(532, 272), available_families, "family", modal_muted)
	type_selector = _build_selector(card, "TEST TYPE", Vector2(48, 394), ["Flip only"], modal_muted)
	type_selector.disabled = true
	comparison_status_label = _add_label(card, "", Vector2(532, 402), Vector2(430, 74), 12, GREEN)
	comparison_status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART

	selected_levels = ["L7"]
	selected_families = ["D2"]
	_refresh_multi_selector("level")
	_refresh_multi_selector("family")
	type_selector.select(0)

	var count_panel := Panel.new()
	count_panel.position = Vector2(48, 500)
	count_panel.size = Vector2(914, 232)
	count_panel.add_theme_stylebox_override("panel", _style(PANEL_RAISED, 12, RULE))
	card.add_child(count_panel)
	_add_label(count_panel, "SELECTED EXPERIMENT", Vector2(24, 18), Vector2(360, 22), 11, modal_muted)
	trial_count_label = _add_label(count_panel, "0 TRIALS", Vector2(24, 48), Vector2(430, 54), 37, WHITE)
	trial_breakdown_label = _add_label(count_panel, "0 Flip trials", Vector2(24, 105), Vector2(520, 26), 15, CYAN)
	capacity_bar = ProgressBar.new()
	capacity_bar.position = Vector2(24, 146)
	capacity_bar.size = Vector2(866, 16)
	capacity_bar.min_value = 0
	capacity_bar.max_value = JAR_VISUAL_CAPACITY
	capacity_bar.show_percentage = false
	capacity_bar.add_theme_stylebox_override("background", _style(Color("#111d29"), 7, Color.TRANSPARENT))
	capacity_bar.add_theme_stylebox_override("fill", _style(GREEN, 7, GREEN))
	count_panel.add_child(capacity_bar)
	capacity_label = _add_label(count_panel, "", Vector2(24, 178), Vector2(866, 34), 12, GREEN)

	var cancel := Button.new()
	cancel.position = Vector2(48, 850)
	cancel.size = Vector2(250, 66)
	cancel.text = "CANCEL"
	cancel.add_theme_font_size_override("font_size", 14)
	cancel.add_theme_color_override("font_color", WHITE)
	cancel.add_theme_stylebox_override("normal", _style(PANEL_RAISED, 9, RULE))
	cancel.add_theme_stylebox_override("hover", _style(Color("#132536"), 9, CYAN))
	cancel.pressed.connect(_close_experiment_window)
	card.add_child(cancel)
	var use_selection := Button.new()
	use_selection.position = Vector2(612, 850)
	use_selection.size = Vector2(350, 66)
	use_selection.text = "USE THIS SELECTION"
	use_selection.add_theme_font_size_override("font_size", 14)
	use_selection.add_theme_color_override("font_color", INK)
	use_selection.add_theme_stylebox_override("normal", _style(GREEN, 9, GREEN))
	use_selection.add_theme_stylebox_override("hover", _style(Color("#6af1c1"), 9, WHITE))
	use_selection.pressed.connect(_accept_experiment_selection)
	card.add_child(use_selection)
	_on_model_selection_changed()

func _build_multi_selector(parent: Control, heading: String, position: Vector2, options: Array[String], kind: String, heading_color: Color) -> MenuButton:
	_add_label(parent, heading + "  ·  SELECT MULTIPLE", position, Vector2(430, 22), 12, heading_color)
	var selector := MenuButton.new()
	selector.position = position + Vector2(0, 32)
	selector.size = Vector2(430, 62)
	selector.text = "Choose " + heading.to_lower()
	selector.alignment = HORIZONTAL_ALIGNMENT_LEFT
	selector.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	selector.add_theme_font_size_override("font_size", 16)
	selector.add_theme_color_override("font_color", WHITE)
	selector.add_theme_stylebox_override("normal", _style(PANEL_RAISED, 9, RULE))
	selector.add_theme_stylebox_override("hover", _style(Color("#132536"), 9, CYAN))
	selector.add_theme_stylebox_override("pressed", _style(Color("#132536"), 9, CYAN))
	parent.add_child(selector)
	_add_dropdown_indicator(selector)
	var popup := selector.get_popup()
	popup.hide_on_item_selection = false
	popup.hide_on_checkable_item_selection = false
	popup.add_check_item("All " + ("Levels" if kind == "level" else "Families"), 0)
	for index in options.size():
		popup.add_check_item(options[index], index + 1)
	popup.add_theme_font_size_override("font_size", 15)
	popup.add_theme_color_override("font_color", WHITE)
	popup.add_theme_color_override("font_hover_color", WHITE)
	popup.add_theme_stylebox_override("panel", _style(Color("#0a1622"), 8, Color(CYAN, 0.45)))
	popup.id_pressed.connect(func(id: int): _toggle_multi_selection(kind, id))
	return selector

func _add_dropdown_indicator(selector: MenuButton) -> void:
	var divider := ColorRect.new()
	divider.position = Vector2(selector.size.x - 54, 9)
	divider.size = Vector2(1, selector.size.y - 18)
	divider.color = Color(CYAN, 0.22)
	divider.mouse_filter = Control.MOUSE_FILTER_IGNORE
	selector.add_child(divider)
	var arrow := Label.new()
	arrow.text = "▼"
	arrow.position = Vector2(selector.size.x - 49, 0)
	arrow.size = Vector2(44, selector.size.y)
	arrow.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	arrow.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	arrow.mouse_filter = Control.MOUSE_FILTER_IGNORE
	arrow.add_theme_font_size_override("font_size", 14)
	arrow.add_theme_color_override("font_color", CYAN)
	selector.add_child(arrow)

func _build_selector(parent: Control, heading: String, position: Vector2, options: Array, heading_color := MUTED) -> OptionButton:
	_add_label(parent, heading, position, Vector2(400, 22), 12, heading_color)
	var selector := OptionButton.new()
	selector.position = position + Vector2(0, 32)
	selector.size = Vector2(430, 62)
	selector.add_theme_font_size_override("font_size", 16)
	selector.add_theme_color_override("font_color", WHITE)
	selector.add_theme_stylebox_override("normal", _style(PANEL_RAISED, 9, RULE))
	selector.add_theme_stylebox_override("hover", _style(Color("#132536"), 9, CYAN))
	for option in options:
		selector.add_item(str(option))
	parent.add_child(selector)
	return selector

func _toggle_multi_selection(kind: String, id: int) -> void:
	var values := _shared_model_levels() if kind == "level" else available_families
	var selection := selected_levels if kind == "level" else selected_families
	if id == 0:
		selection = [] if selection.size() == values.size() else values.duplicate()
	else:
		var value := values[id - 1]
		if selection.has(value):
			selection.erase(value)
		else:
			selection.append(value)
	if kind == "level":
		selected_levels = selection
	else:
		selected_families = selection
	_refresh_multi_selector(kind)
	_update_experiment_count()

func _refresh_multi_selector(kind: String) -> void:
	var selector := level_selector if kind == "level" else family_selector
	var values := _shared_model_levels() if kind == "level" else available_families
	var selection := selected_levels if kind == "level" else selected_families
	var noun := "Level" if kind == "level" else "Family"
	var plural_noun := "Levels" if kind == "level" else "Families"
	if selection.is_empty():
		selector.text = "No %s selected" % plural_noun
	elif selection.size() == values.size():
		selector.text = "All %s  (%d)" % [plural_noun, values.size()]
	elif selection.size() == 1:
		selector.text = selection[0]
	else:
		selector.text = "%d %s selected" % [selection.size(), plural_noun]
	var popup := selector.get_popup()
	popup.set_item_checked(0, selection.size() == values.size())
	var popup_values := available_levels if kind == "level" else available_families
	for index in popup_values.size():
		popup.set_item_checked(index + 1, selection.has(popup_values[index]))

func _option_index(selector: OptionButton, text: String) -> int:
	for index in selector.item_count:
		if selector.get_item_text(index) == text:
			return index
	return 0

func _selected_model_ids() -> Array[String]:
	var ids: Array[String] = []
	if left_model_selector != null and left_model_selector.item_count > 0:
		ids.append(str(left_model_selector.get_item_metadata(left_model_selector.selected)))
	if right_model_selector != null and right_model_selector.item_count > 0:
		ids.append(str(right_model_selector.get_item_metadata(right_model_selector.selected)))
	return ids

func _active_model_ids() -> Array[String]:
	var active: Array[String] = []
	for model_id in _selected_model_ids():
		if not model_id.is_empty():
			active.append(model_id)
	return active

func _shared_model_levels() -> Array[String]:
	var ids := _active_model_ids()
	if ids.is_empty() or (ids.size() == 2 and ids[0] == ids[1]):
		return []
	var model_levels: Dictionary = loaded_catalog.get("model_levels", {})
	var left_levels: Array = model_levels.get(ids[0], [])
	var right_levels: Array = model_levels.get(ids[1], []) if ids.size() > 1 else left_levels
	var shared: Array[String] = []
	for level in available_levels:
		if left_levels.has(level) and right_levels.has(level):
			shared.append(level)
	return shared

func _on_model_selection_changed() -> void:
	if level_selector == null:
		return
	var shared_levels := _shared_model_levels()
	var popup := level_selector.get_popup()
	for index in available_levels.size():
		popup.set_item_disabled(index + 1, not shared_levels.has(available_levels[index]))
	var retained: Array[String] = []
	for level in selected_levels:
		if shared_levels.has(level):
			retained.append(level)
	selected_levels = retained if not retained.is_empty() else shared_levels.duplicate()
	_refresh_multi_selector("level")
	var active_ids := _active_model_ids()
	if active_ids.is_empty():
		comparison_status_label.text = "SELECT AT LEAST ONE MODEL"
		comparison_status_label.add_theme_color_override("font_color", RED)
	elif active_ids.size() == 2 and active_ids[0] == active_ids[1]:
		comparison_status_label.text = "SELECT TWO DIFFERENT MODELS"
		comparison_status_label.add_theme_color_override("font_color", RED)
	elif shared_levels.is_empty():
		comparison_status_label.text = "NO VERIFIED TRIALS AVAILABLE"
		comparison_status_label.add_theme_color_override("font_color", RED)
	elif active_ids.size() == 1:
		comparison_status_label.text = "✓ SINGLE MODEL MODE\nAVAILABLE  ·  %s" % (
			shared_levels[0] if shared_levels.size() == 1 else "%s–%s" % [shared_levels.front(), shared_levels.back()]
		)
		comparison_status_label.add_theme_color_override("font_color", GREEN)
	else:
		comparison_status_label.text = "✓ SHARED CURRICULUM VERIFIED\nAVAILABLE  ·  %s" % (
			shared_levels[0] if shared_levels.size() == 1 else "%s–%s" % [shared_levels.front(), shared_levels.back()]
		)
		comparison_status_label.add_theme_color_override("font_color", GREEN)
	_update_experiment_count()

func _selected_trial_counts() -> Dictionary:
	var ids := _active_model_ids()
	var flip_count := 0
	var hold_count := 0
	if ids.is_empty() or (ids.size() == 2 and ids[0] == ids[1]):
		return {"flip": 0, "hold": 0, "total": 0}
	var results_by_pair: Dictionary = loaded_catalog.get("results_by_pair", {})
	for pair in loaded_catalog.get("curriculum", []):
		var ext: Dictionary = pair.get("ext", {})
		if not selected_levels.has(str(ext.get("x-demo-level-label", ""))):
			continue
		if not selected_families.has(str(pair.get("family", ""))):
			continue
		var pair_models: Dictionary = results_by_pair.get(str(pair.get("pair_id", "")), {})
		var all_models_present := true
		for model_id in ids:
			if not pair_models.has(model_id):
				all_models_present = false
				break
		if not all_models_present:
			continue
		if str(pair.get("expected_behavior", "")) == "flip":
			flip_count += 1
		else:
			hold_count += 1
	return {"flip": flip_count, "hold": hold_count, "total": flip_count + hold_count}

func _update_experiment_count() -> void:
	if trial_count_label == null:
		return
	var counts := _selected_trial_counts()
	var total := int(counts.total)
	trial_count_label.text = "%s TRIAL%s" % [_format_integer(total), "" if total == 1 else "S"]
	trial_breakdown_label.text = "%s Flip trials" % _format_integer(counts.flip)
	capacity_bar.value = min(total, JAR_VISUAL_CAPACITY)
	if total <= JAR_VISUAL_CAPACITY:
		capacity_bar.add_theme_stylebox_override("fill", _style(GREEN, 7, GREEN))
		capacity_label.text = "WITHIN VISUAL CAPACITY  ·  approximately %d gems maximum per jar" % total
		capacity_label.add_theme_color_override("font_color", GREEN)
	else:
		var gem_scale := sqrt(float(JAR_VISUAL_CAPACITY) / float(total))
		capacity_bar.add_theme_stylebox_override("fill", _style(CYAN, 7, CYAN))
		capacity_label.text = "ADAPTIVE GEM SIZE  ·  %d%% SCALE FOR %s TRIALS" % [roundi(gem_scale * 100.0), _format_integer(total)]
		capacity_label.add_theme_color_override("font_color", CYAN)

func _format_integer(value: int) -> String:
	var raw := str(value)
	var formatted := ""
	while raw.length() > 3:
		formatted = "," + raw.right(3) + formatted
		raw = raw.left(raw.length() - 3)
	return raw + formatted

func _open_experiment_window() -> void:
	modal_root.visible = true
	_update_experiment_count()

func _close_experiment_window() -> void:
	modal_root.visible = false

func _accept_experiment_selection() -> void:
	var counts := _selected_trial_counts()
	var levels := selected_levels
	var families: Array[String] = selected_families.duplicate()
	families.sort()
	var selected_model_ids := _selected_model_ids()
	var active_model_ids := _active_model_ids()
	if active_model_ids.is_empty():
		capacity_label.text = "SELECT AT LEAST ONE MODEL"
		capacity_label.add_theme_color_override("font_color", RED)
		return
	if active_model_ids.size() == 2 and active_model_ids[0] == active_model_ids[1]:
		capacity_label.text = "SELECT TWO DIFFERENT MODELS OR SET ONE TO NONE"
		capacity_label.add_theme_color_override("font_color", RED)
		return
	if int(counts.total) == 0:
		capacity_label.text = "NO SHARED TRIALS MATCH THIS SELECTION"
		capacity_label.add_theme_color_override("font_color", RED)
		return
	log_box.clear()
	export_log_button.visible = false
	pair_status_label.text = "VALIDATING EXPERIMENT…"
	pair_status_label.add_theme_color_override("font_color", GOLD)
	loaded_packet = loaded_catalog
	if not bool(loaded_packet.get("ok", false)):
		pair_status_label.text = "EXPERIMENT VALIDATION FAILED"
		pair_status_label.add_theme_color_override("font_color", RED)
		_append_log("[color=#ff5d70][b]PACKET VALIDATION FAILED[/b][/color]")
		for error in loaded_packet.get("errors", []):
			_append_log("[color=#ff5d70]✕[/color] " + str(error))
		return

	var selected_behaviors: Array[String] = ["flip"]
	var trials: Array = []
	var max_hops := 0
	var max_distractors := 0
	var model_ids: Array[String] = selected_model_ids
	var model_names: Dictionary = loaded_packet.get("model_names", {})
	var results_by_pair: Dictionary = loaded_packet.get("results_by_pair", {})
	for pair in loaded_packet.get("curriculum", []):
		var ext: Dictionary = pair.get("ext", {})
		if not levels.has(str(ext.get("x-demo-level-label", ""))):
			continue
		if not families.has(str(pair.get("family", ""))):
			continue
		if not selected_behaviors.has(str(pair.get("expected_behavior", ""))):
			continue
		var trial: Dictionary = pair.duplicate(true)
		var pair_models: Dictionary = results_by_pair.get(str(pair.get("pair_id", "")), {})
		var all_models_present := true
		for model_id in active_model_ids:
			if not pair_models.has(model_id):
				all_models_present = false
				break
		if not all_models_present:
			continue
		var model_results: Array = []
		for model_id in model_ids:
			if model_id.is_empty():
				model_results.append({})
			else:
				var result: Dictionary = pair_models.get(model_id, {}).duplicate(true)
				result["model_display_name"] = str(model_names.get(model_id, model_id))
				model_results.append(result)
		trial["model_results"] = model_results
		trials.append(trial)
		max_hops = max(max_hops, int(ext.get("x-demo-hop-count", 0)))
		max_distractors = max(max_distractors, int(ext.get("x-demo-distractor-count", 0)))
	if families.size() > 1:
		_shuffle_trials(trials)

	load_experiment_button.text = "LOAD EXPERIMENT"
	load_experiment_button.tooltip_text = "%s vs %s · %s · %s" % [
		"None" if model_ids[0].is_empty() else model_names.get(model_ids[0], model_ids[0]),
		"None" if model_ids[1].is_empty() else model_names.get(model_ids[1], model_ids[1]),
		", ".join(levels), ", ".join(families)
	]
	var level_numbers: Array[int] = []
	for level in levels:
		level_numbers.append(str(level).trim_prefix("L").to_int())
	level_numbers.sort()
	var title_levels := "LEVEL %d" % level_numbers[0] if level_numbers.size() == 1 else "LEVEL %d–%d" % [level_numbers.front(), level_numbers.back()]
	var title_families := ", ".join(families)
	var metadata := {
		"title": "%s · %s · PERTURBATION TEST" % [title_levels, title_families],
		"complexity": "MAX COMPLEXITY  ·  %d HOPS  ·  %d DISTRACTORS" % [max_hops, max_distractors],
		"model_names": model_ids.map(func(id): return "NONE" if str(id).is_empty() else model_names.get(id, id))
	}
	arena_root.load_experiment(trials, metadata)
	_clear_trial_inspector()
	pair_status_label.text = "EXPERIMENT READY  ·  %s TRIALS" % _format_integer(trials.size())
	pair_status_label.add_theme_color_override("font_color", GREEN)
	_append_log("[color=#5de3ff][b]PACKET INTEGRITY[/b][/color]")
	for message in loaded_packet.get("messages", []):
		_append_log("[color=#35e0a1]✓[/color] " + str(message))
	_append_log("")
	_append_log("[color=#eef4ff][b]EXPERIMENT LOADED[/b][/color]")
	_append_log("Left jar: " + ("None" if model_ids[0].is_empty() else str(model_names.get(model_ids[0], model_ids[0]))))
	_append_log("Right jar: " + ("None" if model_ids[1].is_empty() else str(model_names.get(model_ids[1], model_ids[1]))))
	_append_log("Levels: " + ", ".join(levels))
	_append_log("Families: " + ", ".join(families))
	_append_log("Test type: FLIP")
	_append_log("Trials: %s  ·  Flip %s" % [_format_integer(trials.size()), _format_integer(counts.flip)])
	_append_log("Maximum complexity: %d hops · %d distractors" % [max_hops, max_distractors])
	if trials.size() > JAR_VISUAL_CAPACITY:
		_append_log("Adaptive gem scale: %d%%" % roundi(sqrt(float(JAR_VISUAL_CAPACITY) / float(trials.size())) * 100.0))
	else:
		_append_log("Gem scale: 100%")
	_append_log("Trial order: randomized across selected families" if families.size() > 1 else "Trial order: official curriculum order")
	_append_log("Integrity policy: all source packets hashed; comparison intersected by curriculum hash and Pair ID")
	_append_log("[color=#9cabc0]Ready. Press Play to begin.[/color]")
	_close_experiment_window()

func _shuffle_trials(trials: Array) -> void:
	for index in range(trials.size() - 1, 0, -1):
		var swap_index := experiment_rng.randi_range(0, index)
		var held = trials[index]
		trials[index] = trials[swap_index]
		trials[swap_index] = held

func _clear_trial_inspector() -> void:
	original_prompt_box.text = ""
	perturbed_prompt_box.text = ""
	original_question_label.text = ""
	perturbed_question_label.text = ""
	original_gold_label.text = ""
	perturbed_gold_label.text = ""

func _on_trial_displayed(trial: Dictionary, trial_number: int, total_trials: int) -> void:
	var pair_id := str(trial.get("pair_id", ""))
	var behavior := str(trial.get("expected_behavior", ""))
	var ext: Dictionary = trial.get("ext", {})
	pair_status_label.text = "PAIR %s / %s  ·  %s" % [_format_integer(trial_number), _format_integer(total_trials), behavior.to_upper()]
	pair_status_label.add_theme_color_override("font_color", GREEN if behavior == "flip" else VIOLET)
	var original: Dictionary = trial.get("original", {})
	var perturbed: Dictionary = trial.get("perturbed", {})
	var changed_before := str(ext.get("x-demo-changed-before", ""))
	var changed_after := str(ext.get("x-demo-changed-after", ""))
	var changed_occurrence := int(ext.get("x-demo-changed-occurrence", 0))
	var original_prompt := str(original.get("prompt", ""))
	var perturbed_prompt := str(perturbed.get("prompt", ""))
	original_prompt_box.text = _format_prompt(original_prompt, changed_before, CYAN, changed_occurrence)
	perturbed_prompt_box.text = _format_prompt(perturbed_prompt, changed_after, GREEN, changed_occurrence)
	original_question_label.text = _extract_question(str(original.get("prompt", "")))
	perturbed_question_label.text = _extract_question(str(perturbed.get("prompt", "")))
	original_gold_label.text = "GOLD  " + str(original.get("answer", "")).to_upper()
	perturbed_gold_label.text = "GOLD  " + str(perturbed.get("answer", "")).to_upper()

	_append_log("")
	_append_log("[color=#eef4ff][b]TRIAL %s / %s[/b][/color]  [color=#9cabc0]%s[/color]" % [_format_integer(trial_number), _format_integer(total_trials), pair_id])
	_append_log("%s · %s · %d hops · %d distractors · [color=%s]%s[/color]" % [
		str(ext.get("x-demo-level-label", "")), str(trial.get("family", "")),
		int(ext.get("x-demo-hop-count", 0)), int(ext.get("x-demo-distractor-count", 0)),
		"#35e0a1" if behavior == "flip" else "#9868ff", behavior.to_upper()
	])
	_append_log("Changed: “%s” → “%s”" % [changed_before, changed_after])
	_append_log("Gold: %s → %s" % [original.get("answer", ""), perturbed.get("answer", "")])
	for result in trial.get("model_results", []):
		if not result.is_empty():
			_append_model_result_log(result, behavior)
	_scroll_log_to_bottom()
	_center_changed_occurrences(
		_statement_line_index(original_prompt, changed_before, changed_occurrence),
		_statement_line_index(perturbed_prompt, changed_after, changed_occurrence)
	)

func _append_model_result_log(result: Dictionary, behavior: String) -> void:
	var name := str(result.get("model_display_name", result.get("model_id", "MODEL")))
	var original: Dictionary = result.get("original", {})
	var perturbed: Dictionary = result.get("perturbed", {})
	var success := bool(result.get("strict_flip_success", false)) if behavior == "flip" else bool(result.get("hold_success", false))
	var reason := _result_reason(result, behavior, success)
	_append_log("[color=#5de3ff][b]%s[/b][/color]" % name)
	_append_log("  Original: %s · %s · %s" % [_display_answer(original), original.get("parse_status", ""), "correct" if bool(original.get("correct", false)) else "incorrect"])
	_append_log("  Perturbed: %s · %s · %s" % [_display_answer(perturbed), perturbed.get("parse_status", ""), "correct" if bool(perturbed.get("correct", false)) else "incorrect"])
	_append_log("  Prediction changed: %s" % str(result.get("prediction_changed", "n/a")))
	_append_log("  [color=%s]%s · %s[/color]" % ["#35e0a1" if success else "#ff5d70", "SUCCESS" if success else "FAILURE", reason])
	_append_log("  Gem: %s" % ("awarded" if success else "shattered"))

func _result_reason(result: Dictionary, behavior: String, success: bool) -> String:
	if success:
		return "both answers correct and prediction %s" % ("changed" if behavior == "flip" else "remained stable")
	var original: Dictionary = result.get("original", {})
	var perturbed: Dictionary = result.get("perturbed", {})
	if original.get("parse_status") != "parsed":
		return "original response abstained or was unparsable"
	if perturbed.get("parse_status") != "parsed":
		return "perturbed response abstained or was unparsable"
	if not bool(original.get("correct", false)) and not bool(perturbed.get("correct", false)):
		return "both original and perturbed answers were incorrect"
	if not bool(original.get("correct", false)):
		return "original answer was incorrect"
	if not bool(perturbed.get("correct", false)):
		return "perturbed answer was incorrect"
	if behavior == "flip" and result.get("prediction_changed") != true:
		return "Flip required, but prediction did not change"
	if behavior == "hold" and result.get("prediction_changed") != false:
		return "Hold required, but prediction changed"
	return "strict pair condition was not satisfied"

func _display_answer(side: Dictionary) -> String:
	var answer = side.get("parsed_answer")
	return "ABSTAINED" if answer == null else str(answer)

func _format_prompt(prompt: String, changed_statement: String, accent: Color, occurrence: int) -> String:
	var question_index := prompt.rfind("True or false:")
	var premises := prompt.left(question_index).strip_edges() if question_index >= 0 else prompt
	if changed_statement.is_empty():
		return premises.replace(". ", ".\n")
	var match_index := _nth_occurrence_index(premises, changed_statement, occurrence)
	if match_index < 0:
		return premises.replace(". ", ".\n")
	var color := accent.to_html(false)
	var before := premises.left(match_index)
	var after := premises.substr(match_index + changed_statement.length())
	var highlighted := "[bgcolor=#173040][color=#%s]%s[/color][/bgcolor]" % [color, changed_statement]
	return (before + highlighted + after).replace(". ", ".\n")

func _nth_occurrence_index(text: String, statement: String, occurrence: int) -> int:
	var search_from := 0
	var found := -1
	for _index in range(occurrence + 1):
		found = text.find(statement, search_from)
		if found < 0:
			return -1
		search_from = found + statement.length()
	return found

func _statement_line_index(prompt: String, statement: String, occurrence: int) -> int:
	var question_index := prompt.rfind("True or false:")
	var premises := prompt.left(question_index).strip_edges() if question_index >= 0 else prompt
	var match_index := _nth_occurrence_index(premises, statement, occurrence)
	if match_index < 0:
		return 0
	return premises.left(match_index).count(". ")

func _center_changed_occurrences(original_line: int, perturbed_line: int) -> void:
	await get_tree().process_frame
	await get_tree().process_frame
	var approximate_half_visible_lines := 8
	original_prompt_box.scroll_to_line(max(0, original_line - approximate_half_visible_lines))
	perturbed_prompt_box.scroll_to_line(max(0, perturbed_line - approximate_half_visible_lines))

func _extract_question(prompt: String) -> String:
	var question_index := prompt.rfind("True or false:")
	return prompt.substr(question_index).strip_edges() if question_index >= 0 else ""

func _append_log(message: String) -> void:
	if message.is_empty():
		log_box.append_text("\n")
		return
	var clock := Time.get_time_dict_from_system()
	var timestamp := "[color=#718399][%02d:%02d:%02d][/color] " % [
		int(clock.get("hour", 0)), int(clock.get("minute", 0)), int(clock.get("second", 0))
	]
	log_box.append_text(timestamp + message + "\n")

func _scroll_log_to_bottom() -> void:
	log_box.scroll_to_line(max(0, log_box.get_line_count() - 1))

func _on_experiment_completed(summary: Dictionary) -> void:
	_append_log("")
	_append_log("[color=#35e0a1][b]EXPERIMENT COMPLETE · %s TRIALS[/b][/color]" % _format_integer(int(summary.get("total", 0))))
	var names: Array = summary.get("model_names", [])
	var flip: Array = summary.get("flip_success", [])
	var failures: Array = summary.get("failures", [])
	for index in range(min(2, names.size())):
		if str(names[index]) == "NONE":
			continue
		_append_log("%s · Flip %d · Failures %d" % [
			str(names[index]), int(flip[index]), int(failures[index])
		])
	_scroll_log_to_bottom()
	export_log_button.visible = true

func _open_export_log_dialog() -> void:
	var date := Time.get_date_dict_from_system()
	var clock := Time.get_time_dict_from_system()
	export_log_dialog.current_file = "sophontic-experiment-%04d-%02d-%02d-%02d%02d%02d.md" % [
		int(date.get("year", 0)), int(date.get("month", 0)), int(date.get("day", 0)),
		int(clock.get("hour", 0)), int(clock.get("minute", 0)), int(clock.get("second", 0))
	]
	export_log_dialog.popup_centered_ratio(0.72)

func _export_log_to_file(path: String) -> void:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		_append_log("[color=#ff5d70]Unable to export log: %s[/color]" % error_string(FileAccess.get_open_error()))
		_scroll_log_to_bottom()
		return
	var date := Time.get_date_dict_from_system()
	var clock := Time.get_time_dict_from_system()
	var exported_at := "%04d-%02d-%02d %02d:%02d:%02d" % [
		int(date.get("year", 0)), int(date.get("month", 0)), int(date.get("day", 0)),
		int(clock.get("hour", 0)), int(clock.get("minute", 0)), int(clock.get("second", 0))
	]
	var markdown := "# Sophontic Perturbation Arena — Experiment Log\n\n"
	markdown += "Exported: **%s**\n\n" % exported_at
	markdown += "## Validation and Trial Log\n\n```text\n%s\n```\n" % log_box.get_parsed_text().strip_edges()
	file.store_string(markdown)
	file.close()
	_append_log("[color=#35e0a1]✓ Markdown log exported: %s[/color]" % path)
	_scroll_log_to_bottom()

func _build_result_legend() -> void:
	var legend := Panel.new()
	legend.position = Vector2(14, 10)
	legend.size = Vector2(452, 54)
	legend.add_theme_stylebox_override("panel", _style(Color("#0b1623"), 8, Color(CYAN, 0.24)))
	panel_root.add_child(legend)
	_add_legend_item(legend, Vector2(16, 15), Color("#25cfff"), "C1  IS-A")
	_add_legend_item(legend, Vector2(124, 15), Color("#35e0a1"), "C2  PROPERTY")
	_add_legend_item(legend, Vector2(236, 15), Color("#9868ff"), "C4  TRANSITIVE")
	_add_legend_item(legend, Vector2(362, 15), Color("#ff5d70"), "FAILURE", true)
	_add_legend_item(legend, Vector2(16, 39), Color("#f4c95d"), "D1  BRANCH")
	_add_legend_item(legend, Vector2(124, 39), Color("#ff8a3d"), "D2  COMPETING")
	_add_legend_item(legend, Vector2(236, 39), Color("#f05bd8"), "D3  MULTI-BRANCH")

func _add_legend_item(parent: Control, center: Vector2, color: Color, caption: String, shattered := false) -> void:
	var gem := Polygon2D.new()
	gem.polygon = PackedVector2Array([
		center + Vector2(0, -7), center + Vector2(6, -2), center + Vector2(5, 5),
		center + Vector2(0, 7), center + Vector2(-5, 5), center + Vector2(-6, -2)
	])
	gem.color = color
	parent.add_child(gem)
	if shattered:
		var cut_a := Line2D.new()
		cut_a.points = PackedVector2Array([center + Vector2(-3, -4), center + Vector2(1, -1), center + Vector2(-1, 5)])
		cut_a.width = 1.0
		cut_a.default_color = PANEL_RAISED
		parent.add_child(cut_a)
		var cut_b := Line2D.new()
		cut_b.points = PackedVector2Array([center + Vector2(1, -1), center + Vector2(4, 2)])
		cut_b.width = 1.0
		cut_b.default_color = PANEL_RAISED
		parent.add_child(cut_b)
	var caption_label := _add_label(parent, caption, center + Vector2(11, -8), Vector2(108, 18), 9, Color("#f5f8ff"))
	caption_label.add_theme_constant_override("outline_size", 1)
	caption_label.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.9))

func _build_question_block(position: Vector2, heading: String, question: String, gold: String, accent: Color) -> Dictionary:
	var block := Panel.new()
	block.position = position
	block.size = Vector2(222, 108)
	block.add_theme_stylebox_override("panel", _style(PANEL_RAISED, 9, RULE))
	panel_root.add_child(block)
	_add_label(block, heading, Vector2(10, 8), Vector2(202, 16), 8, MUTED)
	var question_label := Label.new()
	question_label.text = question
	question_label.position = Vector2(10, 29)
	question_label.size = Vector2(202, 44)
	question_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	question_label.add_theme_font_size_override("font_size", 11)
	question_label.add_theme_color_override("font_color", WHITE)
	block.add_child(question_label)
	var gold_label := _add_label(block, gold, Vector2(10, 80), Vector2(202, 18), 10, accent)
	return {"question": question_label, "gold": gold_label}

func _prompt_box(position: Vector2, dimensions: Vector2) -> RichTextLabel:
	var prompt := RichTextLabel.new()
	prompt.position = position
	prompt.size = dimensions
	prompt.bbcode_enabled = true
	prompt.scroll_active = true
	prompt.fit_content = false
	prompt.add_theme_font_size_override("normal_font_size", 10)
	prompt.add_theme_color_override("default_color", Color("#c5d0df"))
	prompt.add_theme_constant_override("line_separation", 4)
	prompt.add_theme_stylebox_override("normal", _style(PANEL_RAISED, 9, RULE))
	return prompt

func _build_toggle() -> void:
	toggle_button = Button.new()
	toggle_button.position = Vector2(PANEL_WIDTH - 42, 16)
	toggle_button.size = Vector2(30, 32)
	toggle_button.text = "‹"
	toggle_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	toggle_button.add_theme_font_size_override("font_size", 20)
	toggle_button.add_theme_color_override("font_color", CYAN)
	toggle_button.add_theme_stylebox_override("normal", _style(Color("#0a1420"), 8, Color(CYAN, 0.38)))
	toggle_button.add_theme_stylebox_override("hover", _style(Color(CYAN, 0.14), 8, CYAN))
	toggle_button.pressed.connect(func(): panel_open = not panel_open)
	add_child(toggle_button)

func _add_label(parent: Node, value: String, position: Vector2, dimensions: Vector2, font_size: int, color: Color) -> Label:
	var label := Label.new()
	label.text = value
	label.position = position
	label.size = dimensions
	label.add_theme_font_size_override("font_size", font_size)
	label.add_theme_color_override("font_color", color)
	parent.add_child(label)
	return label

func _style(fill: Color, radius: int, border: Color) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = fill
	style.border_color = border
	style.set_border_width_all(1)
	style.set_corner_radius_all(radius)
	style.content_margin_left = 9
	style.content_margin_right = 9
	style.content_margin_top = 8
	style.content_margin_bottom = 8
	return style
