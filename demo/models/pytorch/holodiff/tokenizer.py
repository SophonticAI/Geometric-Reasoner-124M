"""Tokenizer helpers for the Coconut curriculum track.

This module supports the current GPT-2 family reference lane and the first
Mistral-family port lane while keeping one common Coconut tokenizer surface for
the rest of the track.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

try:  # pragma: no cover - exercised in smoke checks
    from tiktoken.core import Encoding
    from tiktoken import get_encoding
except ImportError:  # pragma: no cover - the helper will raise on use
    Encoding = Any  # type: ignore[assignment]
    get_encoding = None  # type: ignore[assignment]

try:  # pragma: no cover - exercised in smoke checks
    import sentencepiece as spm
except ImportError:  # pragma: no cover - the helper will raise on use
    spm = None  # type: ignore[assignment]


ANSWER_PREFIX = "### "
QUESTION_SUFFIX = "\n"
STEP_SUFFIX = "\n"
DEFAULT_BASE_ENCODING = "gpt2"
START_LATENT_TOKEN = "<|start-latent|>"
LATENT_TOKEN = "<|latent|>"
END_LATENT_TOKEN = "<|end-latent|>"
DEFAULT_MISTRAL_TOKENIZER_FILENAME = "tokenizer.model.v3"


@dataclass(frozen=True, slots=True)
class CoconutSpecialTokens:
    start_latent: str = START_LATENT_TOKEN
    latent: str = LATENT_TOKEN
    end_latent: str = END_LATENT_TOKEN

    @property
    def names(self) -> tuple[str, str, str]:
        return (self.start_latent, self.latent, self.end_latent)


@dataclass(frozen=True, slots=True)
class CoconutTokenizer:
    """Family-agnostic tokenizer wrapper with Coconut latent tokens layered on top."""

    base_tokenizer: Any
    base_tokenizer_kind: str
    base_tokenizer_name: str
    base_vocab_size: int
    n_vocab: int
    eos_id: int
    pad_id: int
    special_tokens: CoconutSpecialTokens
    special_token_id_map: Mapping[str, int]
    encode_plain_fn: Callable[[str], list[int]]
    decode_base_fn: Callable[[list[int]], str]

    @property
    def eos_token_id(self) -> int:
        return self.eos_id

    @property
    def pad_token_id(self) -> int:
        return self.pad_id

    @property
    def start_latent_token_id(self) -> int:
        return self.token_to_id(self.special_tokens.start_latent)

    @property
    def latent_token_id(self) -> int:
        return self.token_to_id(self.special_tokens.latent)

    @property
    def end_latent_token_id(self) -> int:
        return self.token_to_id(self.special_tokens.end_latent)

    @property
    def special_token_ids(self) -> dict[str, int]:
        return {
            token: self.token_to_id(token) for token in self.special_tokens.names
        }

    def token_to_id(self, token: str) -> int:
        token_id = self.special_token_id_map.get(token)
        if token_id is None:
            raise KeyError(f"token {token!r} is not registered in this tokenizer")
        return token_id

    def encode_plain(self, text: str) -> list[int]:
        return list(self.encode_plain_fn(text))

    def encode_with_specials(self, text: str) -> list[int]:
        if not text:
            return []
        special_pattern = "|".join(
            re.escape(token) for token in self.special_tokens.names
        )
        if not special_pattern:
            return self.encode_plain(text)
        pieces = re.split(f"({special_pattern})", text)
        encoded: list[int] = []
        for piece in pieces:
            if not piece:
                continue
            token_id = self.special_token_id_map.get(piece)
            if token_id is not None:
                encoded.append(token_id)
            else:
                encoded.extend(self.encode_plain(piece))
        return encoded

    def decode(self, token_ids: Iterable[int]) -> str:
        pieces: list[str] = []
        pending_base_ids: list[int] = []
        special_ids_to_tokens = {
            token_id: token for token, token_id in self.special_token_id_map.items()
        }
        for token_id in token_ids:
            token = special_ids_to_tokens.get(int(token_id))
            if token is None:
                pending_base_ids.append(int(token_id))
                continue
            if pending_base_ids:
                pieces.append(self.decode_base_fn(pending_base_ids))
                pending_base_ids = []
            pieces.append(token)
        if pending_base_ids:
            pieces.append(self.decode_base_fn(pending_base_ids))
        return "".join(pieces)

    def encode_question(self, question: str) -> list[int]:
        return self.encode_plain(question + QUESTION_SUFFIX)

    def encode_step(self, step: str) -> list[int]:
        return self.encode_plain(step + STEP_SUFFIX)

    def encode_answer(self, answer: str) -> list[int]:
        return self.encode_plain(ANSWER_PREFIX + answer) + [self.eos_token_id]

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "base_tokenizer_kind": self.base_tokenizer_kind,
            "base_tokenizer_name": self.base_tokenizer_name,
            "base_vocab_size": self.base_vocab_size,
            "n_vocab": self.n_vocab,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "special_tokens": {
                "start_latent": self.special_tokens.start_latent,
                "latent": self.special_tokens.latent,
                "end_latent": self.special_tokens.end_latent,
                "special_token_ids": self.special_token_ids,
            },
        }


def _resolve_repo_or_local_asset(
    *,
    source: str,
    filename: str,
    revision: str | None = None,
) -> Path:
    candidate = Path(source).expanduser()
    if candidate.is_dir():
        asset_path = candidate / filename
        if asset_path.exists():
            return asset_path
        raise FileNotFoundError(
            f"local pretrained folder {candidate} does not contain {filename}"
        )
    if candidate.is_file():
        return candidate

    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=source,
            filename=filename,
            revision=revision,
        )
    )


def build_gpt2_coconut_tokenizer(
    *,
    special_tokens: CoconutSpecialTokens | None = None,
    base_encoding_name: str = DEFAULT_BASE_ENCODING,
) -> CoconutTokenizer:
    """Construct a GPT-2 style encoding with Coconut special tokens."""

    if get_encoding is None:  # pragma: no cover - import guard
        raise ImportError(
            "tiktoken is required to build the Coconut tokenizer helper"
        )

    special_tokens = special_tokens or CoconutSpecialTokens()
    base = get_encoding(base_encoding_name)
    special_token_map = dict(getattr(base, "_special_tokens"))
    next_token_id = base.n_vocab
    for token in special_tokens.names:
        if token in special_token_map:
            continue
        special_token_map[token] = next_token_id
        next_token_id += 1

    encoding = Encoding(
        name=f"{base_encoding_name}-coconut",
        pat_str=getattr(base, "_pat_str"),
        mergeable_ranks=dict(getattr(base, "_mergeable_ranks")),
        special_tokens=special_token_map,
    )
    return CoconutTokenizer(
        base_tokenizer=encoding,
        base_tokenizer_kind="tiktoken",
        base_tokenizer_name=base_encoding_name,
        base_vocab_size=base.n_vocab,
        n_vocab=encoding.n_vocab,
        eos_id=encoding.eot_token,
        pad_id=encoding.eot_token,
        special_tokens=special_tokens,
        special_token_id_map={
            token: encoding._special_tokens[token]  # noqa: SLF001
            for token in special_tokens.names
        },
        encode_plain_fn=lambda text: list(encoding.encode_ordinary(text)),
        decode_base_fn=lambda token_ids: encoding.decode(token_ids),
    )


def build_mistral_v3_coconut_tokenizer(
    *,
    model_id: str,
    revision: str | None = None,
    special_tokens: CoconutSpecialTokens | None = None,
    tokenizer_filename: str = DEFAULT_MISTRAL_TOKENIZER_FILENAME,
) -> CoconutTokenizer:
    """Construct a Mistral v3 tokenizer surface with Coconut latent tokens."""

    if spm is None:  # pragma: no cover - import guard
        raise ImportError(
            "sentencepiece is required to build the Mistral v3 Coconut tokenizer"
        )

    special_tokens = special_tokens or CoconutSpecialTokens()
    tokenizer_path = _resolve_repo_or_local_asset(
        source=model_id,
        filename=tokenizer_filename,
        revision=revision,
    )
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    base_vocab_size = int(processor.get_piece_size())
    special_token_id_map = {
        token: base_vocab_size + index
        for index, token in enumerate(special_tokens.names)
    }
    eos_id = int(processor.eos_id())
    if eos_id < 0:
        eos_id = 2
    return CoconutTokenizer(
        base_tokenizer=processor,
        base_tokenizer_kind="sentencepiece",
        base_tokenizer_name=tokenizer_path.name,
        base_vocab_size=base_vocab_size,
        n_vocab=base_vocab_size + len(special_tokens.names),
        eos_id=eos_id,
        pad_id=eos_id,
        special_tokens=special_tokens,
        special_token_id_map=special_token_id_map,
        encode_plain_fn=lambda text: list(processor.encode(text, out_type=int)),
        decode_base_fn=lambda token_ids: processor.decode(token_ids),
    )


def build_hf_coconut_tokenizer(
    *,
    pretrained_model_name_or_path: str,
    revision: str | None = None,
    special_tokens: CoconutSpecialTokens | None = None,
    trust_remote_code: bool = False,
) -> CoconutTokenizer:
    """Construct a Coconut tokenizer from a Hugging Face tokenizer.

    This is the tokenizer path for modern HF causal-LM ports such as
    Ministral 3. The latent markers are not added to the tokenizer object
    itself; they are assigned just past the base tokenizer vocabulary so the
    model can be resized once at load time.
    """

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            "transformers is required to build an HF Coconut tokenizer"
        ) from exc

    special_tokens = special_tokens or CoconutSpecialTokens()
    base = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
        fix_mistral_regex=True,
    )
    base_vocab_size = int(len(base))
    special_token_id_map = {
        token: base_vocab_size + index
        for index, token in enumerate(special_tokens.names)
    }

    eos_id_raw = getattr(base, "eos_token_id", None)
    eos_id = int(eos_id_raw) if eos_id_raw is not None else base_vocab_size - 1
    pad_id_raw = getattr(base, "pad_token_id", None)
    pad_id = int(pad_id_raw) if pad_id_raw is not None else eos_id

    def _encode_plain(text: str) -> list[int]:
        return list(base.encode(text, add_special_tokens=False))

    def _decode_base(token_ids: list[int]) -> str:
        try:
            return base.decode(
                token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            return base.decode(token_ids, skip_special_tokens=False)

    return CoconutTokenizer(
        base_tokenizer=base,
        base_tokenizer_kind="huggingface",
        base_tokenizer_name=str(pretrained_model_name_or_path),
        base_vocab_size=base_vocab_size,
        n_vocab=base_vocab_size + len(special_tokens.names),
        eos_id=eos_id,
        pad_id=pad_id,
        special_tokens=special_tokens,
        special_token_id_map=special_token_id_map,
        encode_plain_fn=_encode_plain,
        decode_base_fn=_decode_base,
    )


def snapshot_tokenizer(tokenizer: CoconutTokenizer) -> dict[str, Any]:
    """Return a manifest-friendly tokenizer snapshot."""

    return tokenizer.to_snapshot()
