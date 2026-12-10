extends RefCounted

const REQUIRED_PAIR_RESULT_FIELDS := [
	"schema_version", "curriculum_id", "curriculum_sha256", "run_id", "model_id",
	"pair_id", "expected_behavior", "original", "perturbed", "prediction_changed",
	"strict_flip_success", "hold_success"
]

const EXPECTED_LOCAL_STRICT_FLIPS := {
	"gpt2-vanilla-124m": 31,
	"gpt2-cot-124m": 739,
	"gpt2-coconut-expanded-124m": 1814,
	"sophontic-geometric-reasoning-124m": 3000,
}

static func discover_packet_dirs(packet_root: String) -> Dictionary:
	var found := {"primary": "", "cot": "", "coconut": "", "api": ""}
	var errors: Array[String] = []
	var directory := DirAccess.open(packet_root)
	if directory == null:
		return {"ok": false, "dirs": found, "errors": ["Unable to open selected data folder"]}
	for folder_name in directory.get_directories():
		if folder_name.begins_with("."):
			continue
		var candidate_dir := packet_root.path_join(folder_name)
		var preview_path := candidate_dir.path_join("preview-manifest.json")
		var packet_path := candidate_dir.path_join("packet-manifest.json")
		if FileAccess.file_exists(preview_path):
			var preview_errors: Array[String] = []
			var preview = _read_json(preview_path, preview_errors)
			var preview_models := _declared_model_ids(preview.get("conditions", []))
			if preview_models.has("gpt2-vanilla-124m") and preview_models.has("sophontic-geometric-reasoning-124m"):
				_assign_discovered_packet(found, "primary", candidate_dir, errors)
		if FileAccess.file_exists(packet_path):
			var manifest_errors: Array[String] = []
			var manifest = _read_json(packet_path, manifest_errors)
			if manifest.has("condition"):
				var model_id := str(manifest.get("condition", {}).get("model_id", ""))
				if model_id == "gpt2-cot-124m":
					_assign_discovered_packet(found, "cot", candidate_dir, errors)
				elif model_id == "gpt2-coconut-expanded-124m":
					_assign_discovered_packet(found, "coconut", candidate_dir, errors)
			else:
				var api_models := _declared_model_ids(manifest.get("models", []))
				if api_models.size() == 10 and api_models.has("openrouter-gpt-6-astra"):
					_assign_discovered_packet(found, "api", candidate_dir, errors)
	for role in found:
		if str(found[role]).is_empty():
			errors.append("Required %s packet was not found by manifest inspection" % str(role))
	return {"ok": errors.is_empty(), "dirs": found, "errors": errors}

static func _declared_model_ids(entries: Array) -> Array[String]:
	var ids: Array[String] = []
	for entry in entries:
		var model_id := str(entry.get("model_id", ""))
		if not model_id.is_empty():
			ids.append(model_id)
	return ids

static func _assign_discovered_packet(
	found: Dictionary, role: String, candidate_dir: String, errors: Array[String]
) -> void:
	if not str(found.get(role, "")).is_empty():
		errors.append("More than one %s packet was discovered" % role)
		return
	found[role] = candidate_dir

static func load_catalog(packet_root: String) -> Dictionary:
	var discovery := discover_packet_dirs(packet_root)
	if not bool(discovery.get("ok", false)):
		return {"ok": false, "messages": [], "errors": discovery.get("errors", [])}
	var packet_dirs: Dictionary = discovery.get("dirs", {})
	var primary_dir := str(packet_dirs.get("primary", ""))
	var catalog := load_packet(primary_dir)
	if not bool(catalog.get("ok", false)):
		return catalog
	var errors: Array[String] = catalog.get("errors", [])
	var messages: Array[String] = catalog.get("messages", [])
	var curriculum: Array = catalog.get("curriculum", [])
	var curriculum_by_id := {}
	for pair in curriculum:
		curriculum_by_id[str(pair.get("pair_id", ""))] = pair
	var curriculum_hash := str(catalog.get("preview", {}).get("curriculum", {}).get("sha256", ""))
	var model_ids: Array[String] = catalog.get("model_ids", [])
	var model_names: Dictionary = catalog.get("model_names", {})
	if model_names.has("sophontic-geometric-reasoning-124m"):
		model_names["sophontic-geometric-reasoning-124m"] = "SOPHONTIC 124M"
	var results_by_pair: Dictionary = catalog.get("results_by_pair", {})
	var model_sources := {}
	var model_groups := {}
	for model_id in model_ids:
		model_sources[model_id] = primary_dir.get_file()
		model_groups[model_id] = "local"

	_merge_addition_packet(
		str(packet_dirs.get("cot", "")), "packet-manifest.json", curriculum_hash,
		curriculum_by_id, model_ids, model_names, model_sources, model_groups, "local",
		results_by_pair, messages, errors
	)
	_merge_addition_packet(
		str(packet_dirs.get("coconut", "")), "packet-manifest.json", curriculum_hash,
		curriculum_by_id, model_ids, model_names, model_sources, model_groups, "local",
		results_by_pair, messages, errors
	)
	_merge_addition_packet(
		str(packet_dirs.get("api", "")), "packet-manifest.json", curriculum_hash,
		curriculum_by_id, model_ids, model_names, model_sources, model_groups, "api",
		results_by_pair, messages, errors
	)
	_validate_published_catalog(model_ids, model_groups, results_by_pair, messages, errors)

	var model_levels := {}
	var model_pair_counts := {}
	for model_id in model_ids:
		model_levels[model_id] = []
		model_pair_counts[model_id] = 0
	for pair_id in results_by_pair:
		var pair: Dictionary = curriculum_by_id.get(pair_id, {})
		var level := str(pair.get("ext", {}).get("x-demo-level-label", ""))
		for model_id in results_by_pair[pair_id]:
			model_pair_counts[model_id] = int(model_pair_counts.get(model_id, 0)) + 1
			var levels: Array = model_levels.get(model_id, [])
			if not level.is_empty() and not levels.has(level):
				levels.append(level)
			model_levels[model_id] = levels
	for model_id in model_ids:
		model_levels[model_id].sort_custom(func(a, b): return str(a).trim_prefix("L").to_int() < str(b).trim_prefix("L").to_int())
	messages.append("%d compatible model conditions catalogued" % model_ids.size())
	messages.append("Every selected comparison is intersected by Pair ID")
	return {
		"ok": errors.is_empty(), "messages": messages, "errors": errors,
		"preview": catalog.get("preview", {}), "manifest": catalog.get("manifest", {}),
		"curriculum": curriculum, "results_by_pair": results_by_pair,
		"model_ids": model_ids, "model_names": model_names, "model_levels": model_levels,
		"model_pair_counts": model_pair_counts, "model_sources": model_sources,
		"model_groups": model_groups,
		"curriculum_sha256": curriculum_hash, "packet_dirs": packet_dirs
	}

static func _merge_addition_packet(
	packet_dir: String, manifest_filename: String, curriculum_hash: String,
	curriculum_by_id: Dictionary, model_ids: Array[String], model_names: Dictionary,
	model_sources: Dictionary, model_groups: Dictionary, model_group: String,
	results_by_pair: Dictionary, messages: Array[String], errors: Array[String]
) -> void:
	var manifest = _read_json(packet_dir.path_join(manifest_filename), errors)
	if manifest.is_empty():
		return
	_validate_checksums(packet_dir, messages, errors)
	var packet_hash := str(manifest.get("curriculum", {}).get("sha256", ""))
	_check(packet_hash == curriculum_hash, "Incompatible curriculum hash: " + packet_dir.get_file(), errors)
	var curriculum_file_hash := FileAccess.get_sha256(_resolve_curriculum_path(packet_dir))
	_check("sha256:" + curriculum_file_hash == curriculum_hash, "Curriculum file differs: " + packet_dir.get_file(), errors)
	var pair_results := _read_jsonl(packet_dir.path_join("pair-results.jsonl"), errors)
	var answer_event_count := _validate_answer_events(packet_dir.path_join("answer-events.jsonl"), errors)
	var expected_results := int(manifest.get("artifacts", {}).get("pair_results", {}).get("rows", -1))
	var expected_events := int(manifest.get("artifacts", {}).get("answer_events", {}).get("rows", -1))
	_check(pair_results.size() == expected_results, "Pair-result row count mismatch: " + packet_dir.get_file(), errors)
	_check(answer_event_count == expected_events, "Answer-event row count mismatch: " + packet_dir.get_file(), errors)

	var packet_models := {}
	if manifest.has("condition"):
		var condition: Dictionary = manifest.get("condition", {})
		packet_models[str(condition.get("model_id", ""))] = str(condition.get("model_display_name", ""))
	else:
		for model in manifest.get("models", []):
			packet_models[str(model.get("model_id", ""))] = str(model.get("display_name", ""))
	for model_id in packet_models:
		_check(not model_ids.has(model_id), "Duplicate model condition: " + model_id, errors)
		model_ids.append(model_id)
		model_names[model_id] = packet_models[model_id]
		model_sources[model_id] = packet_dir.get_file()
		model_groups[model_id] = model_group

	for result in pair_results:
		var pair_id := str(result.get("pair_id", ""))
		var model_id := str(result.get("model_id", ""))
		for field in REQUIRED_PAIR_RESULT_FIELDS:
			_check(result.has(field), "PairResult missing %s: %s/%s" % [field, pair_id, model_id], errors)
		_check(result.get("schema_version") == "perturbation-paradigm/PairResult/v1", "Invalid PairResult schema: %s/%s" % [pair_id, model_id], errors)
		_check(curriculum_by_id.has(pair_id), "Result references unknown Pair ID: " + pair_id, errors)
		_check(packet_models.has(model_id), "Result references undeclared model: " + model_id, errors)
		_check(result.get("curriculum_sha256") == curriculum_hash, "Curriculum hash binding mismatch: %s/%s" % [pair_id, model_id], errors)
		if curriculum_by_id.has(pair_id):
			var pair: Dictionary = curriculum_by_id[pair_id]
			_check(result.get("expected_behavior") == pair.get("expected_behavior"), "Behavior mismatch: %s/%s" % [pair_id, model_id], errors)
			_validate_result_math(result, pair, errors)
		if not results_by_pair.has(pair_id):
			results_by_pair[pair_id] = {}
		var pair_models: Dictionary = results_by_pair[pair_id]
		_check(not pair_models.has(model_id), "Duplicate model result: %s/%s" % [pair_id, model_id], errors)
		pair_models[model_id] = result
	messages.append("%s: %s results and %s answer events validated" % [
		packet_dir.get_file(), _format_integer(pair_results.size()), _format_integer(answer_event_count)
	])

static func _validate_published_catalog(
	model_ids: Array[String], model_groups: Dictionary, results_by_pair: Dictionary,
	messages: Array[String], errors: Array[String]
) -> void:
	var local_count := 0
	var api_count := 0
	for model_id in model_ids:
		if model_groups.get(model_id) == "local":
			local_count += 1
		elif model_groups.get(model_id) == "api":
			api_count += 1
	_check(local_count == 4, "Expected four local model conditions, found %d" % local_count, errors)
	_check(api_count == 10, "Expected ten API model conditions, found %d" % api_count, errors)
	_check(model_ids.has("openrouter-gpt-6-astra"), "API v2 is missing GPT-6 Astra", errors)

	var strict_counts := {}
	var pair_counts := {}
	for pair_id in results_by_pair:
		for model_id in results_by_pair[pair_id]:
			pair_counts[model_id] = int(pair_counts.get(model_id, 0)) + 1
			var result: Dictionary = results_by_pair[pair_id][model_id]
			if result.get("strict_flip_success") == true:
				strict_counts[model_id] = int(strict_counts.get(model_id, 0)) + 1
	for model_id in EXPECTED_LOCAL_STRICT_FLIPS:
		_check(int(pair_counts.get(model_id, 0)) == 3000, "Expected 3,000 local pairs for %s" % model_id, errors)
		_check(
			int(strict_counts.get(model_id, 0)) == int(EXPECTED_LOCAL_STRICT_FLIPS[model_id]),
			"Published strict-flip total mismatch for %s" % model_id, errors
		)
	if errors.is_empty():
		messages.append("Published catalog verified: 4 local conditions and 10 API models")
		messages.append("Local strict-flip totals verified: 31, 739, 1,814, and 3,000")

static func load_packet(packet_dir: String) -> Dictionary:
	var messages: Array[String] = []
	var errors: Array[String] = []
	var preview = _read_json(packet_dir.path_join("preview-manifest.json"), errors)
	var curriculum_manifest = _read_json(packet_dir.path_join("test-curriculum.manifest.json"), errors)
	if not errors.is_empty():
		return {"ok": false, "messages": messages, "errors": errors}

	_validate_checksums(packet_dir, messages, errors)
	var curriculum := _read_jsonl(_resolve_curriculum_path(packet_dir), errors)
	var pair_results := _read_jsonl(packet_dir.path_join("pair-results.jsonl"), errors)
	var answer_event_count := _validate_answer_events(packet_dir.path_join("answer-events.jsonl"), errors)
	if not errors.is_empty():
		return {"ok": false, "messages": messages, "errors": errors}

	var expected_curriculum_count := int(preview.get("artifacts", {}).get("test_curriculum", {}).get("row_count", -1))
	var expected_result_count := int(preview.get("artifacts", {}).get("pair_results", {}).get("row_count", -1))
	var expected_event_count := int(preview.get("artifacts", {}).get("answer_events", {}).get("row_count", -1))
	_check(curriculum.size() == expected_curriculum_count, "Curriculum row count does not match preview manifest", errors)
	_check(pair_results.size() == expected_result_count, "Pair-result row count does not match preview manifest", errors)
	_check(answer_event_count == expected_event_count, "Answer-event row count does not match preview manifest", errors)

	var curriculum_by_id := {}
	var ordered_ids: Array[String] = []
	for record in curriculum:
		var pair_id := str(record.get("pair_id", ""))
		_check(record.get("schema_version") == "perturbation-paradigm/PairRecord/v1", "Invalid PairRecord schema: " + pair_id, errors)
		_check(not pair_id.is_empty() and not curriculum_by_id.has(pair_id), "Missing or duplicate Pair ID: " + pair_id, errors)
		var behavior := str(record.get("expected_behavior", ""))
		var original_gold := str(record.get("original", {}).get("answer", ""))
		var perturbed_gold := str(record.get("perturbed", {}).get("answer", ""))
		_check(behavior == "flip" or behavior == "hold", "Invalid expected behavior: " + pair_id, errors)
		_check(original_gold == "True" or original_gold == "False", "Invalid original gold answer: " + pair_id, errors)
		_check(perturbed_gold == "True" or perturbed_gold == "False", "Invalid perturbed gold answer: " + pair_id, errors)
		_check((original_gold != perturbed_gold) == (behavior == "flip"), "Gold answers violate Flip/Hold contract: " + pair_id, errors)
		curriculum_by_id[pair_id] = record
		ordered_ids.append(pair_id)

	var manifest_ids: Array[String] = []
	for level in curriculum_manifest.get("levels", []):
		for pair_id in level.get("pair_ids", []):
			manifest_ids.append(str(pair_id))
	_check(manifest_ids == ordered_ids, "Official manifest order does not match curriculum order", errors)

	var model_names := {}
	var model_ids: Array[String] = []
	for condition in preview.get("conditions", []):
		var model_id := str(condition.get("model_id", ""))
		model_ids.append(model_id)
		model_names[model_id] = str(condition.get("model_display_name", model_id))
	_check(model_ids.size() == 2, "This visual prototype currently requires exactly two model conditions", errors)

	var results_by_pair := {}
	var curriculum_hash := str(preview.get("curriculum", {}).get("sha256", ""))
	for result in pair_results:
		var pair_id := str(result.get("pair_id", ""))
		var model_id := str(result.get("model_id", ""))
		for field in REQUIRED_PAIR_RESULT_FIELDS:
			_check(result.has(field), "PairResult missing %s: %s/%s" % [field, pair_id, model_id], errors)
		_check(result.get("schema_version") == "perturbation-paradigm/PairResult/v1", "Invalid PairResult schema: %s/%s" % [pair_id, model_id], errors)
		_check(curriculum_by_id.has(pair_id), "Result references unknown Pair ID: " + pair_id, errors)
		_check(model_names.has(model_id), "Result references unknown model: " + model_id, errors)
		_check(result.get("curriculum_sha256") == curriculum_hash, "Curriculum hash binding mismatch: %s/%s" % [pair_id, model_id], errors)
		if curriculum_by_id.has(pair_id):
			var pair: Dictionary = curriculum_by_id[pair_id]
			_check(result.get("expected_behavior") == pair.get("expected_behavior"), "Behavior mismatch: %s/%s" % [pair_id, model_id], errors)
			_validate_result_math(result, pair, errors)
		if not results_by_pair.has(pair_id):
			results_by_pair[pair_id] = {}
		var pair_models: Dictionary = results_by_pair[pair_id]
		_check(not pair_models.has(model_id), "Duplicate model result: %s/%s" % [pair_id, model_id], errors)
		pair_models[model_id] = result

	for pair_id in ordered_ids:
		var pair_models: Dictionary = results_by_pair.get(pair_id, {})
		for model_id in model_ids:
			_check(pair_models.has(model_id), "Missing joined result: %s/%s" % [pair_id, model_id], errors)

	messages.append("All supplied SHA-256 fingerprints verified")
	messages.append("Curriculum and result schema versions verified")
	messages.append("%s curriculum pairs validated" % _format_integer(curriculum.size()))
	messages.append("%s pair-result joins validated" % _format_integer(pair_results.size()))
	messages.append("%s answer events structurally validated" % _format_integer(answer_event_count))
	messages.append("Official L1–L10 manifest order verified")
	messages.append("Curriculum hash binding verified for every result")
	messages.append("Strict Flip/Hold scores independently recomputed")
	return {
		"ok": errors.is_empty(), "messages": messages, "errors": errors,
		"preview": preview, "manifest": curriculum_manifest, "curriculum": curriculum,
		"results_by_pair": results_by_pair, "model_ids": model_ids, "model_names": model_names
	}

static func _validate_checksums(packet_dir: String, messages: Array[String], errors: Array[String]) -> void:
	var sums_path := packet_dir.path_join("SHA256SUMS.txt")
	var file := FileAccess.open(sums_path, FileAccess.READ)
	if file == null:
		errors.append("Unable to open SHA256SUMS.txt")
		return
	var checked := 0
	while not file.eof_reached():
		var line := file.get_line().strip_edges()
		if line.is_empty():
			continue
		var parts := line.split("  ", false, 1)
		if parts.size() != 2:
			errors.append("Malformed checksum entry: " + line)
			continue
		var expected := parts[0].strip_edges()
		var filename := parts[1].strip_edges()
		var actual := FileAccess.get_sha256(_resolve_packet_artifact_path(packet_dir, filename))
		_check(not actual.is_empty() and actual == expected, "SHA-256 mismatch: " + filename, errors)
		checked += 1
	messages.append("%d package files fingerprinted" % checked)

static func _resolve_packet_artifact_path(packet_dir: String, filename: String) -> String:
	if filename == "test-curriculum.jsonl":
		return _resolve_curriculum_path(packet_dir)
	return packet_dir.path_join(filename)

static func _resolve_curriculum_path(packet_dir: String) -> String:
	var packet_copy := packet_dir.path_join("test-curriculum.jsonl")
	if FileAccess.file_exists(packet_copy):
		return packet_copy
	# The source repository deduplicates the shared curriculum at
	# demo/data/curriculum while exported packets contain their own copy.
	var shared_copy := packet_dir.get_base_dir().get_base_dir().path_join("curriculum/test-curriculum.jsonl")
	if FileAccess.file_exists(shared_copy):
		return shared_copy
	return packet_copy

static func _validate_answer_events(path: String, errors: Array[String]) -> int:
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		errors.append("Unable to open answer-events.jsonl")
		return 0
	var count := 0
	while not file.eof_reached():
		var line := file.get_line().strip_edges()
		if line.is_empty():
			continue
		var event = JSON.parse_string(line)
		if typeof(event) != TYPE_DICTIONARY:
			errors.append("Invalid answer-event JSON at row %d" % (count + 1))
			continue
		count += 1
		_check(event.get("schema_version") == "perturbation-paradigm/ProducerAnswerEvent/v1", "Invalid answer-event schema at row %d" % count, errors)
		_check(event.get("side") == "original" or event.get("side") == "perturbed", "Invalid answer-event side at row %d" % count, errors)
		_check(event.get("gemstone_state") == ("correct" if bool(event.get("correct", false)) else "incorrect"), "Answer-event gemstone state mismatch at row %d" % count, errors)
	return count

static func _validate_result_math(result: Dictionary, pair: Dictionary, errors: Array[String]) -> void:
	var identity := "%s/%s" % [result.get("pair_id", "?"), result.get("model_id", "?")]
	for side_name in ["original", "perturbed"]:
		var side: Dictionary = result.get(side_name, {})
		var status := str(side.get("parse_status", ""))
		var answer = side.get("parsed_answer")
		_check(status == "parsed" or status == "abstained", "Invalid parse status: " + identity, errors)
		if status == "abstained":
			_check(answer == null and not bool(side.get("correct", true)), "Invalid abstention accounting: " + identity, errors)
		else:
			_check(answer == "True" or answer == "False", "Invalid parsed answer: " + identity, errors)
			_check(bool(side.get("correct", false)) == (answer == pair.get(side_name, {}).get("answer")), "Incorrect correctness flag: " + identity, errors)
	var original_answer = result.get("original", {}).get("parsed_answer")
	var perturbed_answer = result.get("perturbed", {}).get("parsed_answer")
	var prediction_changed = null if original_answer == null or perturbed_answer == null else original_answer != perturbed_answer
	_check(result.get("prediction_changed") == prediction_changed, "prediction_changed mismatch: " + identity, errors)
	var both_correct := bool(result.get("original", {}).get("correct", false)) and bool(result.get("perturbed", {}).get("correct", false))
	if result.get("expected_behavior") == "flip":
		_check(result.get("strict_flip_success") == (both_correct and prediction_changed == true), "Strict Flip score mismatch: " + identity, errors)
		_check(result.get("hold_success") == null, "Flip result contains Hold score: " + identity, errors)
	else:
		_check(result.get("hold_success") == (both_correct and prediction_changed == false), "Hold score mismatch: " + identity, errors)
		_check(result.get("strict_flip_success") == null, "Hold result contains Flip score: " + identity, errors)

static func _read_json(path: String, errors: Array[String]):
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		errors.append("Unable to open " + path.get_file())
		return {}
	var value = JSON.parse_string(file.get_as_text())
	if typeof(value) != TYPE_DICTIONARY:
		errors.append("Invalid JSON: " + path.get_file())
		return {}
	return value

static func _read_jsonl(path: String, errors: Array[String]) -> Array:
	var rows := []
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		errors.append("Unable to open " + path.get_file())
		return rows
	var line_number := 0
	while not file.eof_reached():
		var line := file.get_line().strip_edges()
		if line.is_empty():
			continue
		line_number += 1
		var value = JSON.parse_string(line)
		if typeof(value) != TYPE_DICTIONARY:
			errors.append("Invalid JSONL row: %s:%d" % [path.get_file(), line_number])
		else:
			rows.append(value)
	return rows

static func _check(condition: bool, message: String, errors: Array[String]) -> void:
	if not condition and errors.size() < 100:
		errors.append(message)

static func _format_integer(value: int) -> String:
	var raw := str(value)
	var formatted := ""
	while raw.length() > 3:
		formatted = "," + raw.right(3) + formatted
		raw = raw.left(raw.length() - 3)
	return raw + formatted
