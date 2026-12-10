"""Relative-path launcher for the frozen, cache-bounded MLX evaluator."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    checkpoint_filename: str
    checkpoint_sha256: str
    stage: int


MODELS = {
    "coconut-foundation": ModelSpec(
        checkpoint_filename="step03500.safetensors",
        checkpoint_sha256="fc6bdc7a547c0087bdbac9ac1fd8ff3d0cc61b874d7222d0e8aa07f6d44e6c25",
        stage=4,
    ),
    "cot-terminal": ModelSpec(
        checkpoint_filename="step01000.safetensors",
        checkpoint_sha256="456c96e0a376b0618279cbb1152dfe59842b052f89adace6207956c3afdbad6d",
        stage=0,
    ),
}

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2_CONFIG_SHA256 = "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"
GPT2_WEIGHTS_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"


def package_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "evaluator/eval_mini.py").is_file() and (
            parent / "models"
        ).is_dir():
            return parent
    raise RuntimeError(f"cannot locate package root from {here}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_user_path(value: Path) -> Path:
    value = value.expanduser()
    return value.resolve() if value.is_absolute() else (Path.cwd() / value).resolve()


def default_checkpoint(root: Path, model_name: str, spec: ModelSpec) -> Path:
    release_name = {
        "coconut-foundation": "coconut-foundation-step03500.safetensors",
        "cot-terminal": "cot-terminal-step01000.safetensors",
    }[model_name]
    candidates = [
        root.parent / "weights" / release_name,
        root / "checkpoints" / model_name / spec.checkpoint_filename,
    ]
    return next((path for path in candidates if path.is_file()), candidates[0])


def default_hf_cache(root: Path) -> Path:
    return Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))


def build_local_hf_cache(snapshot: Path, destination: Path) -> Path:
    config = snapshot / "config.json"
    weights = snapshot / "model.safetensors"
    if not config.is_file() or not weights.is_file():
        raise SystemExit(
            "--base-model must contain config.json and model.safetensors"
        )
    observed_config = sha256_file(config)
    observed_weights = sha256_file(weights)
    if observed_config != GPT2_CONFIG_SHA256 or observed_weights != GPT2_WEIGHTS_SHA256:
        raise SystemExit(
            "base-model hash mismatch; expected openai-community/gpt2 revision "
            f"{GPT2_REVISION}"
        )

    repo = destination / "models--openai-community--gpt2"
    refs = repo / "refs"
    target = repo / "snapshots" / GPT2_REVISION
    refs.mkdir(parents=True)
    target.mkdir(parents=True)
    (refs / "main").write_text(GPT2_REVISION, encoding="utf-8")
    (target / "config.json").symlink_to(config)
    (target / "model.safetensors").symlink_to(weights)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one of the two frozen MiniBench comparison checkpoints through "
            "the historical greedy evaluator."
        )
    )
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "exact model checkpoint; relative paths are resolved from the current "
            "directory"
        ),
    )
    base = parser.add_mutually_exclusive_group()
    base.add_argument(
        "--base-model",
        type=Path,
        help=(
            "directory containing the pinned GPT-2 config.json and "
            "model.safetensors"
        ),
    )
    base.add_argument(
        "--hf-cache",
        type=Path,
        help="Hugging Face hub cache containing pinned openai-community/gpt2",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="single prompt to evaluate")
    source.add_argument(
        "--input", type=Path, help="JSONL rows containing at least id and prompt"
    )
    parser.add_argument("--output", type=Path, help="JSONL output path for --input")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument(
        "--skip-checkpoint-hash",
        action="store_true",
        help="skip the exact-weight integrity check (not recommended)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = package_root()
    spec = MODELS[args.model]
    checkpoint = (
        resolve_user_path(args.checkpoint)
        if args.checkpoint
        else default_checkpoint(root, args.model, spec)
    )
    if not checkpoint.is_file():
        raise SystemExit(f"missing checkpoint: {checkpoint}")
    if not args.skip_checkpoint_hash:
        observed = sha256_file(checkpoint)
        if observed != spec.checkpoint_sha256:
            raise SystemExit(
                f"checkpoint hash mismatch for {args.model}: {observed}"
            )

    input_path = args.input.resolve() if args.input else None
    output_path = args.output.resolve() if args.output else None
    if input_path and not input_path.is_file():
        raise SystemExit(f"missing input: {input_path}")
    if input_path and output_path is None:
        raise SystemExit("--output is required with --input")

    evaluator = root / "evaluator/eval_mini.py"
    track = root / "runtime/coconut-curriculum"
    with tempfile.TemporaryDirectory(prefix="lr-mlx-home-") as temporary:
        synthetic_home = Path(temporary)
        if args.base_model:
            hf_cache = build_local_hf_cache(
                resolve_user_path(args.base_model), synthetic_home / "hf-cache"
            )
        else:
            source_cache = (
                resolve_user_path(args.hf_cache)
                if args.hf_cache
                else default_hf_cache(root)
            )
            snapshot = source_cache / "models--openai-community--gpt2" / "snapshots" / GPT2_REVISION
            hf_cache = build_local_hf_cache(snapshot, synthetic_home / "hf-cache")

        env = os.environ.copy()
        env.update(
            {
                "HF_HOME": str(hf_cache.parent),
                "HF_HUB_CACHE": str(hf_cache),
                "HF_HUB_OFFLINE": "1",
                "PYTHONPATH": os.pathsep.join(
                    filter(
                        None,
                        [
                            str(track / "src"),
                            env.get("PYTHONPATH", ""),
                        ],
                    )
                ),
            }
        )

        # Preload the packaged modules before the frozen evaluator's legacy
        # import-path probe. Keep the caller's HOME unchanged.
        bootstrap = (
            "import runpy,sys; from pathlib import Path; "
            "import autoresearch_coconut.pretrained_gpt2,autoresearch_coconut.tokenizer; "
            "script=sys.argv[1]; sys.argv=sys.argv[1:]; "
            "sys.path.insert(0,str(Path(script).parent)); "
            "runpy.run_path(script,run_name='__main__')"
        )
        command = [
            sys.executable,
            "-c", bootstrap,
            str(evaluator),
            "--checkpoint",
            str(checkpoint),
            "--stage",
            str(spec.stage),
            "--steps",
            "5",
            "--c-thought",
            "1",
            "--seq-len",
            str(args.seq_len),
            "--max-tokens",
            str(args.max_tokens),
        ]
        if args.prompt is not None:
            command.extend(["--prompt", args.prompt])
        else:
            command.extend(["--input", str(input_path), "--output", str(output_path)])

        completed = subprocess.run(command, env=env, cwd=root / "evaluator")
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
