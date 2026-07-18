"""CPU-only interface contract for fair internal-memory comparisons.

This is plumbing, not a learned Canvas result. Fake hidden states stand in for
frozen-LLM activations. All implementations expose reset/write/read/step/stats.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import torch


@dataclass
class MemoryStats:
    scalar_capacity: int
    stored_tokens: int = 0
    write_cells: int = 0
    read_cells: int = 0
    write_calls: int = 0
    read_calls: int = 0
    step_calls: int = 0


class Memory(ABC):
    """The GPU implementation must preserve this interface and stat semantics."""
    def __init__(self, dim: int = 256, top_k: int = 4):
        self.dim, self.top_k = dim, top_k
        self.stats_state: MemoryStats
        self.reset()

    @abstractmethod
    def reset(self) -> None: ...
    @abstractmethod
    def write(self, h_t: torch.Tensor) -> None: ...
    @abstractmethod
    def read(self, query: torch.Tensor) -> torch.Tensor: ...
    def step(self) -> None: self.stats_state.step_calls += 1
    def stats(self) -> dict: return asdict(self.stats_state)
    def save(self, path: Path) -> None: torch.save({"state": self._state_dict(), "stats": self.stats()}, path)
    def load(self, path: Path) -> None:
        item = torch.load(path, weights_only=True); self._load_state_dict(item["state"]); self.stats_state = MemoryStats(**item["stats"])
    @abstractmethod
    def _state_dict(self) -> dict: ...
    @abstractmethod
    def _load_state_dict(self, item: dict) -> None: ...


class RecursiveVector(Memory):
    def __init__(self, capacity: int = 16384, **kwargs):
        self.capacity = capacity
        super().__init__(**kwargs)
    def reset(self):
        if self.capacity % self.dim: raise ValueError("capacity must be divisible by dim")
        self.state = torch.zeros(self.capacity // self.dim, self.dim); self.stats_state = MemoryStats(self.capacity)
    def write(self, h_t):
        # One global recurrent state: all blocks are updated. This is capacity-matched,
        # but intentionally not computation-matched to top-k memories.
        self.state = 0.9 * self.state + 0.1 * h_t; self.stats_state.write_calls += 1; self.stats_state.write_cells += len(self.state)
    def read(self, query):
        self.stats_state.read_calls += 1; self.stats_state.read_cells += len(self.state); return self.state.mean(0)
    def _state_dict(self): return {"state": self.state}
    def _load_state_dict(self, item): self.state = item["state"]


class Slots(Memory):
    def __init__(self, slots: int = 64, **kwargs): self.slots = slots; super().__init__(**kwargs)
    def reset(self):
        self.state = torch.zeros(self.slots, self.dim); self.stats_state = MemoryStats(self.slots * self.dim)
    def _addresses(self, v): return torch.topk(torch.tanh(v[:self.slots]), min(self.top_k, self.slots)).indices
    def write(self, h_t):
        idx = self._addresses(h_t); self.state[idx] = 0.9 * self.state[idx] + 0.1 * h_t
        self.stats_state.write_calls += 1; self.stats_state.write_cells += len(idx)
    def read(self, query):
        idx = self._addresses(query); self.stats_state.read_calls += 1; self.stats_state.read_cells += len(idx); return self.state[idx].mean(0)
    def _state_dict(self): return {"state": self.state}
    def _load_state_dict(self, item): self.state = item["state"]


class Canvas2D(Slots):
    """No dense state scan: address selection comes only from h/query values."""
    def __init__(self, height: int = 8, width: int = 8, **kwargs): self.height, self.width = height, width; super().__init__(slots=height * width, **kwargs)
    def _state_dict(self): return {"state": self.state, "height": self.height, "width": self.width}
    def _load_state_dict(self, item): self.state = item["state"]


class SlidingWindowKV(Memory):
    def __init__(self, window: int = 64, **kwargs): self.window = window; super().__init__(**kwargs)
    def reset(self):
        self.state = torch.zeros(self.window, self.dim); self.cursor = 0; self.count = 0; self.stats_state = MemoryStats(self.window * self.dim)
    def write(self, h_t):
        self.state[self.cursor] = h_t; self.cursor = (self.cursor + 1) % self.window; self.count = min(self.count + 1, self.window)
        self.stats_state.write_calls += 1; self.stats_state.write_cells += 1; self.stats_state.stored_tokens = self.count
    def read(self, query):
        k = min(self.top_k, self.count); self.stats_state.read_calls += 1; self.stats_state.read_cells += k
        if not k: return torch.zeros(self.dim)
        # Recency-only read: no full-window similarity scan is hidden in this baseline.
        indices = [(self.cursor - 1 - i) % self.window for i in range(k)]
        return self.state[indices].mean(0)
    def _state_dict(self): return {"state": self.state, "cursor": self.cursor, "count": self.count}
    def _load_state_dict(self, item): self.state, self.cursor, self.count = item["state"], item["cursor"], item["count"]


def make_all(dim: int = 256, top_k: int = 4) -> dict[str, Memory]:
    return {"vector": RecursiveVector(dim=dim, top_k=top_k), "slots": Slots(dim=dim, top_k=top_k), "canvas": Canvas2D(dim=dim, top_k=top_k), "sliding_kv": SlidingWindowKV(dim=dim, top_k=top_k)}
