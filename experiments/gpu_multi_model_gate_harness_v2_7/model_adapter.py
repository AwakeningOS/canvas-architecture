"""Stable model boundary for the multi-model gate harness."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


class GateApprovalRequired(RuntimeError):
    """Raised when a later-gate method lacks explicit authorization."""


@dataclass(frozen=True)
class NextTokenScore:
    greedy_token_id: int
    greedy_token_text: str
    candidate_digit_logits: dict[str, float]
    latency_seconds: float
    input_repetition: bool = False
    token_pieces: list[str] = field(default_factory=list)
    diagnostic: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    model_key: str
    dtype: str
    device: str
    hidden_size: int | None
    layer_count: int | None
    tokenizer_id: str
    chat_template_used: bool
    peak_vram_bytes: int
    adapter_kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelAdapter(ABC):
    @abstractmethod
    def load_model(self, config: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def score_next_token(self, prompt: str, *, item: dict[str, Any], mode: str) -> NextTokenScore:
        raise NotImplementedError

    @abstractmethod
    def capture_activation(self, prompt: str, layer: int, position: int) -> Any:
        raise GateApprovalRequired("Gate A activation capture requires explicit GO")

    @abstractmethod
    def patch_activation(self, prompt: str, layer: int, position: int, value: Any) -> NextTokenScore:
        raise GateApprovalRequired("Gate B activation patching requires explicit GO")

    @abstractmethod
    def get_model_metadata(self) -> ModelMetadata:
        raise NotImplementedError

    @abstractmethod
    def unload_model(self) -> None:
        raise NotImplementedError

