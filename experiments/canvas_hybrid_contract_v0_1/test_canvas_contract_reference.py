import dataclasses
import unittest

from canvas_contract_reference import NumericCanvas, RoutingProposal, WriteGate


class CanvasContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = NumericCanvas(height=3, width=3, depth=2)
        self.gate = WriteGate(height=3, width=3, top_k=2)

    def test_proposal_has_no_payload_channel(self) -> None:
        fields = {item.name for item in dataclasses.fields(RoutingProposal)}
        self.assertTrue(fields.isdisjoint({"payload", "value", "replacement", "canvas_delta"}))

    def test_hard_top_k_and_nonselected_bit_preservation(self) -> None:
        proposal = RoutingProposal(
            addresses=((0, 0), (1, 1), (2, 2)),
            scores=(0.2, 0.9, 0.7),
            labels=("low", "high", "mid"),
        )
        decision = self.gate.decide(proposal)
        self.assertEqual(decision.addresses, ((1, 1), (2, 2)))
        before = self.canvas.snapshot_bytes()
        self.canvas.overwrite(decision, ((1.5, 2.5), (3.5, 4.5)))
        after = self.canvas.snapshot_bytes()
        for address in before:
            if address not in decision.addresses:
                self.assertEqual(before[address], after[address])
        self.assertEqual(self.canvas.read(decision.addresses), ((1.5, 2.5), (3.5, 4.5)))

    def test_invalid_routing_is_rejected_before_write(self) -> None:
        before = self.canvas.snapshot_bytes()
        with self.assertRaises(ValueError):
            self.gate.decide(RoutingProposal(addresses=((4, 0),), scores=(1.0,)))
        self.assertEqual(before, self.canvas.snapshot_bytes())

    def test_duplicate_routing_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.gate.decide(
                RoutingProposal(addresses=((0, 0), (0, 0)), scores=(1.0, 0.5))
            )

    def test_rollback_restores_bit_equivalent_state(self) -> None:
        before = self.canvas.snapshot_bytes()
        decision = self.gate.decide(
            RoutingProposal(addresses=((0, 1), (2, 1)), scores=(0.8, 0.7))
        )
        self.canvas.overwrite(decision, ((9.0, 8.0), (7.0, 6.0)))
        self.canvas.rollback()
        self.assertEqual(before, self.canvas.snapshot_bytes())


if __name__ == "__main__":
    unittest.main()

