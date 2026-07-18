"""Activation-source boundary for fake CPU and future frozen-backbone sources."""
from __future__ import annotations
from abc import ABC, abstractmethod
import torch


class ActivationSource(ABC):
    dim: int = 256
    @abstractmethod
    def event_hidden(self, event) -> torch.Tensor: ...
    @abstractmethod
    def query_hidden(self, object_id: int) -> torch.Tensor: ...


class FakeActivationSource(ActivationSource):
    """Test-only deterministic stand-in; never use its scores as model results."""
    def event_hidden(self, event):
        h=torch.zeros(self.dim); h[event.target % 64]=1; h[64+event.value]=1; h[128+(hash(event.kind)%64)]=1; return h
    def query_hidden(self, object_id):
        h=torch.zeros(self.dim); h[object_id % 64]=1; return h


class FrozenBackboneActivationSource(ActivationSource):
    """GPU implementation contract.

    Implementations must hold backbone parameters frozen, return the chosen
    layer's final-token hidden state on the model device, and record model ID,
    layer, tokenizer revision, dtype, and device in the run manifest.
    """
    def __init__(self, model_id: str, layer: int, dim: int):
        self.model_id, self.layer, self.dim = model_id, layer, dim
    def event_hidden(self, event): raise NotImplementedError("Connect Gemma/other frozen backbone after GPU registry entry")
    def query_hidden(self, object_id): raise NotImplementedError("Connect Gemma/other frozen backbone after GPU registry entry")
