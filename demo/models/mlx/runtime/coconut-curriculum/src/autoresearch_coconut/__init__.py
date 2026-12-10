"""Coconut curriculum helpers for the autoresearch project."""

from .curriculum import StageConfig, StageSchedule, summarize_schedule, summarize_stage
from .data import (
    CoconutExample,
    CurriculumMetadata,
    DatasetValidationError,
    LoadedCoconutDataset,
    Provenance,
    load_coconut_jsonl,
    summarize_coconut_dataset,
    validate_coconut_record,
)
from .manifests import RunManifestWriter, build_canonical_manifest, default_run_id
from .tokenizer import (
    ANSWER_PREFIX,
    END_LATENT_TOKEN,
    LATENT_TOKEN,
    START_LATENT_TOKEN,
    CoconutSpecialTokens,
    CoconutTokenizer,
    build_gpt2_coconut_tokenizer,
    build_mistral_v3_coconut_tokenizer,
    snapshot_tokenizer,
)

try:
    from .supervised import (
        CoconutBatch,
        CoconutFeature,
        CoconutPrompt,
        build_coconut_feature,
        build_coconut_features,
        build_question_latent_prompt,
        collate_coconut_features,
    )
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    CoconutBatch = None
    CoconutFeature = None
    CoconutPrompt = None
    build_coconut_feature = None
    build_coconut_features = None
    build_question_latent_prompt = None
    collate_coconut_features = None

try:
    from .model import CoconutModel, CoconutModelConfig, CoconutOutputs, LOSS_IGNORE_INDEX
    from .pretrained_gpt2 import (
        GPT2CoconutConfig,
        GPT2CoconutModel,
        load_pretrained_gpt2_coconut_model,
    )
    from .pretrained_mistral import (
        MistralCoconutConfig,
        MistralCoconutModel,
        load_pretrained_mistral_coconut_model,
    )
except ModuleNotFoundError as exc:
    if exc.name != "mlx":
        raise
    CoconutModel = None
    CoconutModelConfig = None
    CoconutOutputs = None
    LOSS_IGNORE_INDEX = None
    GPT2CoconutConfig = None
    GPT2CoconutModel = None
    load_pretrained_gpt2_coconut_model = None
    MistralCoconutConfig = None
    MistralCoconutModel = None
    load_pretrained_mistral_coconut_model = None

__all__ = [
    "ANSWER_PREFIX",
    "CoconutBatch",
    "CoconutExample",
    "CoconutFeature",
    "CoconutModel",
    "CoconutModelConfig",
    "CoconutOutputs",
    "CoconutPrompt",
    "CoconutSpecialTokens",
    "CoconutTokenizer",
    "CurriculumMetadata",
    "DatasetValidationError",
    "END_LATENT_TOKEN",
    "GPT2CoconutConfig",
    "GPT2CoconutModel",
    "LOSS_IGNORE_INDEX",
    "LATENT_TOKEN",
    "LoadedCoconutDataset",
    "MistralCoconutConfig",
    "MistralCoconutModel",
    "Provenance",
    "RunManifestWriter",
    "START_LATENT_TOKEN",
    "StageConfig",
    "StageSchedule",
    "build_coconut_feature",
    "build_coconut_features",
    "build_question_latent_prompt",
    "build_canonical_manifest",
    "build_gpt2_coconut_tokenizer",
    "build_mistral_v3_coconut_tokenizer",
    "default_run_id",
    "collate_coconut_features",
    "load_coconut_jsonl",
    "load_pretrained_gpt2_coconut_model",
    "load_pretrained_mistral_coconut_model",
    "summarize_coconut_dataset",
    "summarize_schedule",
    "summarize_stage",
    "snapshot_tokenizer",
    "validate_coconut_record",
]
