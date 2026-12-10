"""Manifest writing utilities for the Coconut curriculum track.

This module intentionally uses the standard library only. It provides a small
run-manifest API that tracks the shared repository schema closely enough for an
initial Coconut-track implementation:

- build a canonical manifest dictionary
- write `manifest.json` into a run directory
- update nested manifest sections over time
- finalize a run as success or crash
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import traceback
from typing import Any, Mapping

from autoresearch_coconut.track_time import (
    TRACK_TIMEZONE_LABEL,
    TRACK_TIMEZONE_NAME,
    default_run_id,
    local_now,
    local_timestamp,
    parse_track_timestamp,
    utc_now,
    utc_timestamp,
)

SCHEMA_VERSION = "1.0"
DEFAULT_PHASE_STEP = "step1"
DEFAULT_TRACK = "coconut_curriculum"
DEFAULT_MODE = "curriculum_supervised"
DEFAULT_STATUS = "running"
MANIFEST_FILENAME = "manifest.json"


def _jsonify(value: Any) -> Any:
    """Convert common Python values into JSON-safe values."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return local_timestamp(value)
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {value}"
    if isinstance(value, Mapping):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonify(item) for item in value]
    return str(value)


def _deep_update(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge updates into a manifest dictionary."""

    for key, value in updates.items():
        normalized = _jsonify(value)
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(normalized, dict)
        ):
            _deep_update(base[key], normalized)
        else:
            base[key] = normalized
    return base


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".manifest-",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(_jsonify(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def _find_repo_root(start: Path | None = None) -> Path | None:
    """Walk upwards until a git repo root is found."""

    current = (start or Path(__file__).resolve()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _run_git(args: list[str], repo_root: Path | None) -> str | None:
    """Run a git command and return stripped stdout on success."""

    if repo_root is None:
        return None
    try:
        output = subprocess.check_output(
            ["git", *args],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = output.strip()
    return value or None


def _git_remote_map(repo_root: Path | None) -> dict[str, str] | None:
    """Return a remote-name to URL mapping."""

    if repo_root is None:
        return None
    names_raw = _run_git(["remote"], repo_root)
    if not names_raw:
        return None
    remotes: dict[str, str] = {}
    for name in names_raw.splitlines():
        url = _run_git(["remote", "get-url", name], repo_root)
        if url:
            remotes[name] = url
    return remotes or None


def _git_dirty(repo_root: Path | None) -> bool | None:
    """Return whether the repository has uncommitted changes."""

    if repo_root is None:
        return None
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(output.strip())


def _capture_code_snapshot(repo_root: Path | None, run_dir: Path) -> str | None:
    """Persist a dirty-worktree snapshot into the run directory when needed."""

    if repo_root is None:
        return None
    dirty = _git_dirty(repo_root)
    if not dirty:
        return None

    snapshot_dir = run_dir / "code_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    status = _run_git(["status", "--porcelain=v1", "-uall"], repo_root) or ""
    diff_head = _run_git(["diff", "--binary", "HEAD"], repo_root) or ""
    untracked_raw = _run_git(["ls-files", "--others", "--exclude-standard", "-z"], repo_root) or ""
    untracked_files = [item for item in untracked_raw.split("\0") if item]

    (snapshot_dir / "status.txt").write_text(f"{status}\n", encoding="utf-8")
    (snapshot_dir / "worktree.patch").write_text(diff_head, encoding="utf-8")

    copied_untracked: list[str] = []
    if untracked_files:
        untracked_root = snapshot_dir / "untracked"
        for relative in untracked_files:
            source = repo_root / relative
            if not source.is_file():
                continue
            destination = untracked_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied_untracked.append(relative)

    metadata = {
        "captured_at": local_timestamp(),
        "captured_utc": utc_timestamp(),
        "repo_root": str(repo_root),
        "head_commit": _run_git(["rev-parse", "HEAD"], repo_root),
        "head_branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root),
        "status_path": str(snapshot_dir / "status.txt"),
        "worktree_patch_path": str(snapshot_dir / "worktree.patch"),
        "untracked_files": copied_untracked,
    }
    (snapshot_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return str(snapshot_dir)


def _dependency_fingerprint(repo_root: Path | None) -> str | None:
    """Hash a small set of dependency-defining files when present."""

    if repo_root is None:
        return None
    candidates = [
        repo_root / "uv.lock",
        repo_root / "pyproject.toml",
        repo_root / "tracks" / "coconut-curriculum" / "pyproject.toml",
    ]
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        return None
    digest = hashlib.sha256()
    for path in existing:
        digest.update(str(path.relative_to(repo_root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def _default_provenance(
    *,
    repo_root: Path | None,
    run_dir: Path,
    operator: str | None,
    baseline_run_id: str | None,
    parent_run_id: str | None,
) -> dict[str, Any]:
    remotes = _git_remote_map(repo_root)
    return {
        "git_commit": _run_git(["rev-parse", "HEAD"], repo_root),
        "git_branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root),
        "git_dirty": _git_dirty(repo_root),
        "repo_remote_origin": remotes.get("origin") if remotes else None,
        "repo_remote_upstream": remotes.get("upstream") if remotes else None,
        "parent_run_id": parent_run_id,
        "baseline_run_id": baseline_run_id,
        "operator": operator,
        "launch_command": " ".join(sys.argv) if sys.argv else None,
        "code_snapshot": _capture_code_snapshot(repo_root, run_dir),
        "experiment_ticket": None,
        "run_group_id": None,
        "retry_of_run_id": None,
        "remotes": remotes,
        "notes_ref": None,
        "session_id": None,
        "message_range": None,
    }


def _default_environment(*, backend: str | None, device: str | None) -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "backend": backend,
        "device": device,
        "dependency_lock": _dependency_fingerprint(_find_repo_root()),
        "node_count": None,
        "world_size": None,
        "rank": None,
        "interconnect": None,
    }


def _default_data() -> dict[str, Any]:
    return {
        "dataset_id": None,
        "dataset_version": None,
        "tokenizer_id": None,
        "tokenizer_version": None,
        "annotation_format": None,
        "annotation_version": None,
        "curriculum_dataset_manifest": None,
        "topic_id": None,
        "well_id": None,
        "retrieval_context_id": None,
    }


def _default_config() -> dict[str, Any]:
    return {
        "seed": None,
        "model_name": None,
        "num_params_m": None,
        "curriculum_stage_count": None,
        "curriculum_stage_index": None,
        "latent_span_policy": None,
        "loss_mask_policy": None,
        "optimizer_reset_policy": None,
        "answer_supervision_policy": None,
        "seq_len": None,
        "batch_size": None,
        "grad_accum_steps": None,
        "learning_rate": None,
        "weight_decay": None,
        "optimizer": None,
        "lr_schedule": None,
        "max_train_steps": None,
        "max_train_tokens": None,
        "eval_interval": None,
        "eval_batch_size": None,
        "checkpoint_retention_policy": None,
        "precision": None,
        "gradient_checkpointing": None,
        "notes": [],
    }


def _default_metrics() -> dict[str, Any]:
    return {
        "training_seconds": None,
        "total_seconds": None,
        "peak_memory_mb": None,
        "num_steps": None,
        "eval_primary": None,
        "stage_transition_count": None,
        "curriculum_completion_ratio": None,
        "train_loss_final": None,
        "val_loss_final": None,
        "best_metric_name": None,
        "best_metric_value": None,
        "best_checkpoint_step": None,
        "memory_reserved_mb": None,
        "memory_active_mb": None,
        "tokens_seen": None,
        "tokens_per_second": None,
        "examples_seen": None,
        "eval_breakdown": None,
        "eval_interpretation": None,
        "semantic_selection_summary": None,
        "adherence_pressure_summary": None,
        "class_balance_summary": None,
        "degeneration_summary": None,
        "capability_preservation": None,
        "spectral_decay_summary": None,
        "cycle_gap": None,
        "turbulence_chattering_ratio": None,
        "failure_reason": None,
        "nan_detected": None,
        "diverged": None,
        "flow_marks_seen": None,
        "fumble_marks_seen": None,
        "activation_capture_ref": None,
        "skill_vector_ref": None,
        "merge_candidate_ref": None,
    }


def _default_artifacts(run_dir: Path) -> dict[str, Any]:
    return {
        "run_dir": str(run_dir),
        "manifest_path": str(run_dir / MANIFEST_FILENAME),
        "train_log_path": str(run_dir / "train.log"),
        "stdout_path": None,
        "stderr_path": None,
        "results_row_ref": None,
        "checkpoints": [],
        "best_checkpoint": None,
        "final_checkpoint": None,
        "checkpoint_retention": None,
        "eval_outputs": [],
        "dataset_snapshot": None,
        "tokenizer_snapshot": None,
        "plots": [],
        "capability_eval_report": None,
        "spectral_report": None,
        "turbulence_report": None,
        "crash_dump": None,
        "profiler_trace": None,
        "activation_snapshot": None,
    }


def _default_governance() -> dict[str, Any]:
    return {
        "policy_version": None,
        "decision": None,
        "reason": None,
        "comparison_target": None,
        "promotion_tier": None,
        "promotion_candidate": None,
        "blockers": [],
        "risk_flags": [],
        "reviewer": None,
        "reviewed_utc": None,
        "next_action": None,
        "failure_attribution": None,
        "failure_attribution_confidence": None,
        "notes": [],
        "gate_id": None,
        "signoff_required": None,
        "signoff_state": None,
    }


def build_canonical_manifest(
    *,
    run_dir: str | Path,
    run_id: str | None = None,
    description: str,
    phase_step: str = DEFAULT_PHASE_STEP,
    track: str = DEFAULT_TRACK,
    mode: str = DEFAULT_MODE,
    status: str = DEFAULT_STATUS,
    operator: str | None = None,
    backend: str | None = None,
    device: str | None = None,
    baseline_run_id: str | None = None,
    parent_run_id: str | None = None,
    timestamps: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    data: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, Any] | None = None,
    governance: Mapping[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Build a canonical manifest dictionary for the Coconut track."""

    resolved_run_dir = Path(run_dir).expanduser().resolve()
    repo_root = _find_repo_root(resolved_run_dir)
    now = local_now()
    manifest_run_id = run_id or default_run_id(now)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": manifest_run_id,
        "phase_step": phase_step,
        "track": track,
        "mode": mode,
        "status": status,
        "description": description,
        "timestamps": {
            "timezone_name": TRACK_TIMEZONE_NAME,
            "timezone_label": TRACK_TIMEZONE_LABEL,
            "start_at": local_timestamp(now),
            "start_utc": utc_timestamp(now),
            "end_at": None,
            "end_utc": None,
            "duration_seconds": None,
        },
        "provenance": _default_provenance(
            repo_root=repo_root,
            run_dir=resolved_run_dir,
            operator=operator,
            baseline_run_id=baseline_run_id,
            parent_run_id=parent_run_id,
        ),
        "environment": _default_environment(backend=backend, device=device),
        "data": _default_data(),
        "config": _default_config(),
        "metrics": _default_metrics(),
        "artifacts": _default_artifacts(resolved_run_dir),
        "governance": _default_governance(),
        "notes": [],
    }
    for section in (
        ("timestamps", timestamps),
        ("provenance", provenance),
        ("environment", environment),
        ("data", data),
        ("config", config),
        ("metrics", metrics),
        ("artifacts", artifacts),
        ("governance", governance),
    ):
        name, updates = section
        if updates:
            _deep_update(manifest[name], updates)
    if notes:
        manifest["notes"] = [_jsonify(item) for item in notes]
    return manifest


def write_manifest(manifest: Mapping[str, Any], run_dir: str | Path) -> Path:
    """Write a manifest into a run directory and return the manifest path."""

    resolved_run_dir = Path(run_dir).expanduser().resolve()
    manifest_path = resolved_run_dir / MANIFEST_FILENAME
    payload = dict(_jsonify(manifest))
    payload.setdefault("artifacts", {})
    payload["artifacts"]["run_dir"] = str(resolved_run_dir)
    payload["artifacts"]["manifest_path"] = str(manifest_path)
    _atomic_json_write(manifest_path, payload)
    return manifest_path


@dataclass
class RunManifestWriter:
    """Mutable helper for creating and finalizing Coconut run manifests."""

    run_dir: Path
    manifest: dict[str, Any]

    @classmethod
    def create(
        cls,
        run_dir: str | Path,
        *,
        run_id: str | None = None,
        description: str,
        phase_step: str = DEFAULT_PHASE_STEP,
        track: str = DEFAULT_TRACK,
        mode: str = DEFAULT_MODE,
        status: str = DEFAULT_STATUS,
        operator: str | None = None,
        backend: str | None = None,
        device: str | None = None,
        baseline_run_id: str | None = None,
        parent_run_id: str | None = None,
        timestamps: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        environment: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        governance: Mapping[str, Any] | None = None,
        notes: list[str] | None = None,
    ) -> "RunManifestWriter":
        """Create a writer, initialize a manifest, and persist it immediately."""

        resolved_run_dir = Path(run_dir).expanduser().resolve()
        manifest = build_canonical_manifest(
            run_dir=resolved_run_dir,
            run_id=run_id,
            description=description,
            phase_step=phase_step,
            track=track,
            mode=mode,
            status=status,
            operator=operator,
            backend=backend,
            device=device,
            baseline_run_id=baseline_run_id,
            parent_run_id=parent_run_id,
            timestamps=timestamps,
            provenance=provenance,
            environment=environment,
            data=data,
            config=config,
            metrics=metrics,
            artifacts=artifacts,
            governance=governance,
            notes=notes,
        )
        writer = cls(run_dir=resolved_run_dir, manifest=manifest)
        writer.write()
        return writer

    @classmethod
    def load(cls, run_dir: str | Path) -> "RunManifestWriter":
        """Load an existing manifest from disk."""

        resolved_run_dir = Path(run_dir).expanduser().resolve()
        manifest_path = resolved_run_dir / MANIFEST_FILENAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(run_dir=resolved_run_dir, manifest=manifest)

    @property
    def manifest_path(self) -> Path:
        """Return the manifest path for this writer."""

        return self.run_dir / MANIFEST_FILENAME

    def write(self) -> Path:
        """Persist the current manifest state and return the manifest path."""

        return write_manifest(self.manifest, self.run_dir)

    def update(
        self,
        *,
        timestamps: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        environment: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        governance: Mapping[str, Any] | None = None,
        notes: list[str] | None = None,
        **top_level: Any,
    ) -> dict[str, Any]:
        """Merge updates into the manifest and persist them."""

        nested_updates = {
            "timestamps": timestamps,
            "provenance": provenance,
            "environment": environment,
            "data": data,
            "config": config,
            "metrics": metrics,
            "artifacts": artifacts,
            "governance": governance,
        }
        for name, updates in nested_updates.items():
            if updates:
                _deep_update(self.manifest[name], updates)
        if top_level:
            _deep_update(self.manifest, top_level)
        if notes:
            self.manifest.setdefault("notes", [])
            self.manifest["notes"].extend(_jsonify(note) for note in notes)
        self.write()
        return self.manifest

    def finalize_success(
        self,
        *,
        metrics: Mapping[str, Any] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        governance: Mapping[str, Any] | None = None,
        notes: list[str] | None = None,
        decision: str | None = None,
        reason: str | None = None,
        ended_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Finalize a run as successfully completed."""

        finished_at = ended_at or local_now()
        started = self.manifest["timestamps"].get("start_at") or self.manifest["timestamps"].get(
            "start_utc"
        )
        duration_seconds = None
        if started:
            started_dt = parse_track_timestamp(started)
            duration_seconds = round((finished_at - started_dt).total_seconds(), 6)
        self.manifest["status"] = "completed"
        self.manifest["timestamps"]["end_at"] = local_timestamp(finished_at)
        self.manifest["timestamps"]["end_utc"] = utc_timestamp(finished_at)
        self.manifest["timestamps"]["duration_seconds"] = duration_seconds
        governance_updates: dict[str, Any] = {}
        if decision is not None:
            governance_updates["decision"] = decision
        if reason is not None:
            governance_updates["reason"] = reason
        return self.update(
            metrics=metrics,
            artifacts=artifacts,
            governance={**governance_updates, **(dict(governance or {}))},
            notes=notes,
        )

    def finalize_crash(
        self,
        exc: BaseException | None = None,
        *,
        failure_reason: str | None = None,
        metrics: Mapping[str, Any] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        governance: Mapping[str, Any] | None = None,
        notes: list[str] | None = None,
        crash_dump_path: str | Path | None = None,
        ended_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Finalize a run as crashed or aborted due to an exception."""

        finished_at = ended_at or local_now()
        started = self.manifest["timestamps"].get("start_at") or self.manifest["timestamps"].get(
            "start_utc"
        )
        duration_seconds = None
        if started:
            started_dt = parse_track_timestamp(started)
            duration_seconds = round((finished_at - started_dt).total_seconds(), 6)
        reason = failure_reason
        extra_notes = list(notes or [])
        if exc is not None:
            reason = reason or f"{type(exc).__name__}: {exc}"
            extra_notes.append(
                "".join(traceback.format_exception_only(type(exc), exc)).strip()
            )
        self.manifest["status"] = "crash"
        self.manifest["timestamps"]["end_at"] = local_timestamp(finished_at)
        self.manifest["timestamps"]["end_utc"] = utc_timestamp(finished_at)
        self.manifest["timestamps"]["duration_seconds"] = duration_seconds
        metrics_updates: dict[str, Any] = {
            "failure_reason": reason,
            "diverged": self.manifest["metrics"].get("diverged"),
        }
        if metrics:
            metrics_updates.update(dict(metrics))
        artifact_updates: dict[str, Any] = {}
        if crash_dump_path is not None:
            artifact_updates["crash_dump"] = str(Path(crash_dump_path))
        if artifacts:
            artifact_updates.update(dict(artifacts))
        governance_updates: dict[str, Any] = {
            "decision": "crash",
            "reason": reason,
        }
        if governance:
            governance_updates.update(dict(governance))
        return self.update(
            metrics=metrics_updates,
            artifacts=artifact_updates,
            governance=governance_updates,
            notes=extra_notes,
        )

    def finalize_interrupted(
        self,
        *,
        failure_reason: str | None = None,
        metrics: Mapping[str, Any] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        governance: Mapping[str, Any] | None = None,
        notes: list[str] | None = None,
        ended_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Finalize a run as intentionally or externally interrupted."""

        finished_at = ended_at or local_now()
        started = self.manifest["timestamps"].get("start_at") or self.manifest["timestamps"].get(
            "start_utc"
        )
        duration_seconds = None
        if started:
            started_dt = parse_track_timestamp(started)
            duration_seconds = round((finished_at - started_dt).total_seconds(), 6)
        self.manifest["status"] = "interrupted"
        self.manifest["timestamps"]["end_at"] = local_timestamp(finished_at)
        self.manifest["timestamps"]["end_utc"] = utc_timestamp(finished_at)
        self.manifest["timestamps"]["duration_seconds"] = duration_seconds
        metrics_updates: dict[str, Any] = {
            "failure_reason": failure_reason,
            "diverged": self.manifest["metrics"].get("diverged"),
        }
        if metrics:
            metrics_updates.update(dict(metrics))
        governance_updates: dict[str, Any] = {
            "decision": "interrupted",
            "reason": failure_reason or "run interrupted",
        }
        if governance:
            governance_updates.update(dict(governance))
        return self.update(
            metrics=metrics_updates,
            artifacts=artifacts,
            governance=governance_updates,
            notes=notes,
        )


__all__ = [
    "DEFAULT_MODE",
    "DEFAULT_PHASE_STEP",
    "DEFAULT_STATUS",
    "DEFAULT_TRACK",
    "MANIFEST_FILENAME",
    "RunManifestWriter",
    "SCHEMA_VERSION",
    "build_canonical_manifest",
    "default_run_id",
    "local_now",
    "local_timestamp",
    "parse_track_timestamp",
    "utc_now",
    "utc_timestamp",
    "write_manifest",
]
