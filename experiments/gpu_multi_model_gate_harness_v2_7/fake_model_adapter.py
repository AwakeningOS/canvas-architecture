"""Deterministic fake adapter for safety, scoring, and resume tests."""
from __future__ import annotations

import time
from typing import Any

from model_adapter import GateApprovalRequired, ModelAdapter, ModelMetadata, NextTokenScore


class FakeModelAdapter(ModelAdapter):
    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.loaded = False

    def load_model(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.loaded = True

    def _scenario(self, item: dict[str, Any], mode: str) -> str:
        overrides = self.config.get("fake_scenarios", {})
        return overrides.get(f"{item['id']}:{mode}", overrides.get(mode, "correct"))

    def score_next_token(self, prompt: str, *, item: dict[str, Any], mode: str) -> NextTokenScore:
        if not self.loaded:
            raise RuntimeError("fake model is not loaded")
        scenario = self._scenario(item, mode)
        delay = float(self.config.get("fake_delay_seconds", 0))
        if scenario == "timeout":
            delay = max(delay, float(self.config.get("timeout_seconds", 0.05)) + 0.02)
        if delay:
            time.sleep(delay)
        truth = int(item["answer"])
        wrong = (truth + 1) % 7
        surfaces = {
            "correct": (truth + 100, str(truth), truth),
            "wrong": (wrong + 100, str(wrong), wrong),
            "out_of_range": (107, "7", truth),
            "text": (900, "answer", truth),
            "whitespace": (901, "   ", truth),
            "space_digit": (truth + 200, f" {truth}", truth),
            "multi_token_number": (910, "1", truth),
            "timeout": (truth + 100, str(truth), truth),
            "repeat": (truth + 100, str(truth), truth),
        }
        token_id, text, restricted = surfaces.get(scenario, surfaces["correct"])
        logits = {str(value): float(10 if value == restricted else -value) for value in range(7)}
        pieces = ["1", "0"] if scenario == "multi_token_number" else [text]
        return NextTokenScore(
            greedy_token_id=token_id, greedy_token_text=text,
            candidate_digit_logits=logits, latency_seconds=delay,
            input_repetition=scenario == "repeat", token_pieces=pieces,
            diagnostic={"fake_scenario": scenario, "hypothetical_multitoken": scenario == "multi_token_number"},
        )

    def capture_activation(self, prompt: str, layer: int, position: int) -> Any:
        raise GateApprovalRequired("fake Gate A remains approval-gated")

    def patch_activation(self, prompt: str, layer: int, position: int, value: Any) -> NextTokenScore:
        raise GateApprovalRequired("fake Gate B remains approval-gated")

    def get_model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_id=str(self.config.get("model_id", "fake/model")),
            model_key=str(self.config.get("model_key", "fake-model")),
            dtype=str(self.config.get("dtype", "fake")), device=str(self.config.get("device", "cpu")),
            hidden_size=int(self.config.get("hidden_size", 1024)),
            layer_count=int(self.config.get("layer_count", 24)),
            tokenizer_id=str(self.config.get("tokenizer", "fake-tokenizer")),
            chat_template_used=bool(self.config.get("use_chat_template", False)),
            peak_vram_bytes=int(self.config.get("fake_peak_vram_bytes", 0)), adapter_kind="fake")

    def unload_model(self) -> None:
        self.loaded = False

