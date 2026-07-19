"""CPU-only reference implementation of the Canvas write boundary.

This module tests architectural contracts only. It does not model an LLM,
J-lens, Translator, or learned routing quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
from typing import Iterable, Sequence


Cell = tuple[float, ...]
Address = tuple[int, int]


def _cell_bytes(cell: Cell) -> bytes:
    return b"".join(struct.pack("!d", value) for value in cell)


@dataclass(frozen=True)
class RoutingProposal:
    """Metadata-only routing proposal. It deliberately has no payload field."""

    addresses: tuple[Address, ...]
    scores: tuple[float, ...]
    labels: tuple[str, ...] = ()
    source: str = "j_lens"

    def __post_init__(self) -> None:
        if len(self.addresses) != len(self.scores):
            raise ValueError("addresses and scores must have equal length")


@dataclass(frozen=True)
class WriteDecision:
    addresses: tuple[Address, ...]
    source: str


class WriteGate:
    def __init__(self, height: int, width: int, top_k: int) -> None:
        if height <= 0 or width <= 0 or top_k <= 0:
            raise ValueError("height, width, and top_k must be positive")
        self.height = height
        self.width = width
        self.top_k = top_k

    def decide(self, proposal: RoutingProposal) -> WriteDecision:
        seen: set[Address] = set()
        ranked: list[tuple[float, Address]] = []
        for address, score in zip(proposal.addresses, proposal.scores):
            row, col = address
            if not (0 <= row < self.height and 0 <= col < self.width):
                raise ValueError(f"out-of-range address: {address}")
            if address in seen:
                raise ValueError(f"duplicate address: {address}")
            if not math.isfinite(score):
                raise ValueError("routing score must be finite")
            seen.add(address)
            ranked.append((score, address))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return WriteDecision(
            addresses=tuple(address for _, address in ranked[: self.top_k]),
            source=proposal.source,
        )


@dataclass
class UpdateRecord:
    previous: dict[Address, Cell]
    decision: WriteDecision


@dataclass
class NumericCanvas:
    height: int
    width: int
    depth: int
    cells: list[list[Cell]] = field(init=False)
    history: list[UpdateRecord] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0 or self.depth <= 0:
            raise ValueError("canvas dimensions must be positive")
        zero = tuple(0.0 for _ in range(self.depth))
        self.cells = [[zero for _ in range(self.width)] for _ in range(self.height)]

    def snapshot_bytes(self) -> dict[Address, bytes]:
        return {
            (row, col): _cell_bytes(self.cells[row][col])
            for row in range(self.height)
            for col in range(self.width)
        }

    def overwrite(
        self, decision: WriteDecision, payloads: Sequence[Cell]
    ) -> UpdateRecord:
        if len(decision.addresses) != len(payloads):
            raise ValueError("one payload is required per selected address")
        if len(set(decision.addresses)) != len(decision.addresses):
            raise ValueError("decision contains duplicate addresses")
        previous: dict[Address, Cell] = {}
        for address, payload in zip(decision.addresses, payloads):
            row, col = address
            if not (0 <= row < self.height and 0 <= col < self.width):
                raise ValueError(f"out-of-range address: {address}")
            if len(payload) != self.depth or not all(map(math.isfinite, payload)):
                raise ValueError("payload has wrong depth or non-finite values")
            previous[address] = self.cells[row][col]
        for (row, col), payload in zip(decision.addresses, payloads):
            self.cells[row][col] = tuple(payload)
        record = UpdateRecord(previous=previous, decision=decision)
        self.history.append(record)
        return record

    def rollback(self) -> UpdateRecord:
        if not self.history:
            raise RuntimeError("no update to roll back")
        record = self.history.pop()
        for (row, col), cell in record.previous.items():
            self.cells[row][col] = cell
        return record

    def read(self, addresses: Iterable[Address]) -> tuple[Cell, ...]:
        result = []
        for row, col in addresses:
            if not (0 <= row < self.height and 0 <= col < self.width):
                raise ValueError(f"out-of-range address: {(row, col)}")
            result.append(self.cells[row][col])
        return tuple(result)

