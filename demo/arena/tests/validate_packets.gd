extends SceneTree

const ExperimentPacketLoader = preload("res://scripts/experiment_packet_loader.gd")

func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.is_empty():
		push_error("Usage: godot --headless --path . --script res://tests/validate_packets.gd -- /path/to/exported-packets")
		quit(2)
		return
	var catalog := ExperimentPacketLoader.load_catalog(args[0])
	for message in catalog.get("messages", []):
		print("OK: " + str(message))
	if not bool(catalog.get("ok", false)):
		for error in catalog.get("errors", []):
			push_error(str(error))
		quit(1)
		return
	print("Packet integration validation passed.")
	quit(0)
