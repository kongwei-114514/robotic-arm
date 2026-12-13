"""Offline tests, no camera or serial port access."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.rose_transfer import Transfer
from scripts.sort_blocks import Sorting, bm, cat_route, clock_route, k


class RecoveryTest(unittest.TestCase):
    def test_rose_carry_error_stops_without_releasing(self):
        t = Transfer.__new__(Transfer)
        t.mc = Mock()
        t.possible_load = True
        t.pickup = Mock(return_value=True)
        t.carry = Mock(side_effect=RuntimeError("motion failed"))
        t.release = Mock()
        with self.assertRaisesRegex(RuntimeError, "motion failed"):
            t.finish()
        t.mc.stop.assert_called_once()
        t.release.assert_not_called()

    def setUp(self):
        # Keep mock stop/pump messages out of hardware operators' consoles.
        self.enterContext(redirect_stdout(StringIO()))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.arm = Sorting.__new__(Sorting)
        t = self.arm
        t.run = Path(self.temp.name)
        self.old = bm.folder
        self.addCleanup(setattr, bm, "folder", self.old)
        bm.folder = t.run
        t.name = "cat"
        t.mc = Mock()
        t.mc.set_basic_output.return_value = 1
        t.a = np.zeros(6)
        t.c = np.array([45, -63, 420, 0, 0, 0])
        t.pumping = True
        t.loaded = True
        t.observe = Mock()

    @patch("scripts.sort_blocks.time.sleep")
    def test_loaded_stop_never_vents_or_restarts(self, delay):
        t = self.arm
        with patch.object(bm, "verified", side_effect=RuntimeError("read failed")):
            t.fault(RuntimeError("frame missing"))
        t.mc.stop.assert_called_once()
        t.mc.set_basic_output.assert_not_called()
        state = json.loads((t.run / "transfer_state.json").read_text())
        self.assertEqual(state["stage"], "hold")
        with self.assertRaises(RuntimeError):
            t.start_check()

    @patch("scripts.sort_blocks.time.sleep")
    def test_unloaded_abort_releases_pump(self, delay):
        t = self.arm
        t.loaded = False
        with patch.object(bm, "verified", return_value=(t.a, t.c)):
            t.fault(RuntimeError("no seal"))
        self.assertFalse(t.pumping)
        self.assertEqual(t.mc.set_basic_output.call_args_list[-1].args, (2, 1))

    def test_wrong_destination_rejected(self):
        t = self.arm
        for name, q in [("cat", cat_route(146, -124)[1][-1]), ("clock", clock_route()[2][-1])]:
            with patch.object(bm, "verified", return_value=(q, k.fk(q))):
                t.name = name
                t.release_check()
                t.name = "clock" if name == "cat" else "cat"
                with self.assertRaises(RuntimeError):
                    t.release_check()
        t.mc.set_basic_output.assert_not_called()

    @patch("scripts.sort_blocks.time.sleep")
    def test_missing_output_reply_not_marked_vented(self, delay):
        t = self.arm
        t.mc.set_basic_output.side_effect = [1, -1, 1, 1]
        with self.assertRaisesRegex(RuntimeError, "no BASIC acknowledgement"):
            t.off()
        self.assertTrue(t.pumping)
        self.assertEqual(
            [c.args for c in t.mc.set_basic_output.call_args_list], [(5, 1), (2, 0), (5, 1), (2, 1)]
        )
        self.assertFalse((t.run / "transfer_state.json").exists())
