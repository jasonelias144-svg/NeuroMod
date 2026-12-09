"""Integration tests for autonomously synthesized neuromod_micro_pkg."""
import unittest
import kernel
import ledger
class TestMicroPkg(unittest.TestCase):
    def test_kernel_and_bounded_ledger(self):
        self.assertEqual(kernel.weighted_salience([], []), 0.0)
        self.assertEqual(kernel.weighted_salience([0.8, 0.4], [3.0, 1.0]), 0.7)
        lg = ledger.MicroLedger(16)
        for i in range(24):
            lg.add_scored(f'item_{i}', [i / 24.0], [1.0])
        self.assertEqual(len(lg.records), 16)
