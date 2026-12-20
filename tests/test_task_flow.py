"""What one failed pick does to the rest of an instruction. Stub arm and stub pictures, no hardware."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
from team import robot

BIN = {"center": [137.8, -276.0], "deg": 52.8, "color": "red", "slot": "C"}


class Bench:
    """Blocks on a board: {name: xy}. `fails`: name -> how often picking it goes wrong."""

    def __init__(self, blocks, fails=(), raises=None):
        self.blocks, self.fails, self.raises = dict(blocks), dict(fails), raises
        self.maybe_held, self.recovered, self.tried = False, 0, []

    def name_at(self, xy):
        return min(self.blocks, key=lambda n: np.linalg.norm(np.subtract(self.blocks[n], xy)))

    def pick(self, block):
        name = self.name_at(block["xy"])
        self.tried.append(name)
        if self.fails.get(name, 0):
            self.fails[name] -= 1
            if self.raises:
                raise self.raises
            return False
        self.maybe_held = True
        return True

    def drop(self, bin_, block):
        del self.blocks[self.name_at(block["xy"])]
        self.maybe_held = False
        return {"picked": True, "dropped": True, "bin_error_mm": 1.0}

    def hub(self):
        pass

    def recover(self):
        self.recovered += 1
        self.maybe_held = False


class Picture:
    """Stands in for main.Scene. `labels`: what CLIP calls each block this time."""

    frame = model = info = None

    def __init__(self, bench, run, labels=None):
        self.bench, self.run = bench, run
        self.blocks = [{"xy": list(xy)} for xy in bench.blocks.values()]
        self.labels = labels or list(bench.blocks)

    def select(self, task):
        if not self.blocks:
            raise main.Failed("no block")
        return [(b, n, 1.0) for b, n in zip(self.blocks, self.labels)]

    def destination(self, task):
        return BIN

    def picture(self, chosen=()):
        return np.zeros((4, 4, 3), np.uint8)


class FlowTest(unittest.TestCase):
    THREE = {"cat": (150, -100), "dog": (189, -100), "clock": (150, -139)}

    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)

    def carry_out(self, text, bench, labels=None):
        before = dict(bench.blocks)

        def look(name="scene"):
            return Picture(bench, self.run_dir, labels)

        look.empty = None

        def clear(frame, empty, model, info, block):
            return all(tuple(block["xy"]) != tuple(xy) for xy in bench.blocks.values())

        with patch("main.picker.spot_is_clear", clear):
            results = main.carry_out(text, Picture(bench, self.run_dir), look, bench)
        return results, set(before) - set(bench.blocks)

    def test_motion_error_is_recovered_and_tried_again(self):
        bench = Bench({"cat": (150, -100)}, {"cat": 1}, RuntimeError("not moving: the path would dip to z=113"))
        results, gone = self.carry_out("put the cat into the red bin", bench)
        self.assertEqual((results[0]["ok"], results[0]["attempts"], bench.recovered), (True, 2, 1))
        self.assertEqual(gone, {"cat"})

    def test_blocked_arm_stops_at_once(self):
        bench = Bench(self.THREE, {"cat": 1}, robot.Blocked("unexpected motion"))
        with self.assertRaises(robot.Blocked):
            self.carry_out("put all blocks into the red bin", bench)
        self.assertEqual(bench.tried, ["cat"])

    def test_motion_error_with_a_held_block_lets_go_and_tries_again(self):
        bench = Bench({"cat": (150, -100)}, {"cat": 1}, RuntimeError("not moving: the path would dip to z=113"))
        bench.maybe_held = True
        results, gone = self.carry_out("put the cat into the red bin", bench)
        self.assertEqual((results[0]["ok"], results[0]["attempts"], bench.recovered), (True, 2, 1))
        self.assertEqual(gone, {"cat"})

    def test_retry_does_not_need_the_same_name(self):
        bench = Bench({"cat": (150, -100), "dog": (189, -100)}, {"cat": 1})
        results, gone = self.carry_out("put the cat into the red bin", bench, labels=["knife", "dog"])
        self.assertTrue(results[0]["ok"])
        self.assertEqual(gone, {"cat"})

    def test_all_goes_on_after_a_block_that_fails_twice(self):
        bench = Bench(self.THREE, {"cat": 2})
        results, gone = self.carry_out("put all blocks into the red bin", bench)
        self.assertEqual([r["ok"] for r in results], [False, True, True])
        self.assertEqual(gone, {"dog", "clock"})
        self.assertEqual(bench.tried, ["cat", "cat", "dog", "clock"])

    def test_all_keeps_its_results_when_one_block_has_no_way_to_the_bin(self):
        bench = Bench(self.THREE)
        drop = bench.drop

        def no_way_for_the_dog(bin_, block):
            if bench.name_at(block["xy"]) != "dog":
                return drop(bin_, block)
            bench.maybe_held = False
            raise main.picker.Unreachable("no way to the red bin")

        bench.drop = no_way_for_the_dog
        results, gone = self.carry_out("put all blocks into the red bin", bench)
        self.assertEqual([r["ok"] for r in results], [True, False, True])
        self.assertEqual(gone, {"cat", "clock"})

    def test_refused_carry_lets_go_and_fails_only_that_block(self):
        bench = Bench(self.THREE)
        drop = bench.drop

        def refused_for_the_dog(bin_, block):
            if bench.name_at(block["xy"]) != "dog":
                return drop(bin_, block)
            raise RuntimeError("not moving: the path would dip to z=150 (< 195)")

        bench.drop = refused_for_the_dog
        results, gone = self.carry_out("put all blocks into the red bin", bench)
        self.assertEqual([r["ok"] for r in results], [True, False, True])
        self.assertEqual((gone, bench.recovered, bench.maybe_held), ({"cat", "clock"}, 1, False))

    def test_all_is_no_success_if_a_block_is_not_found_again(self):
        bench = Bench(self.THREE)
        select, seen = Picture.select, []

        def forgets_the_dog(picture, task):
            seen.append(1)
            found = select(picture, task)
            return found if len(seen) == 1 else [c for c in found if c[1] != "dog"]

        with patch.object(Picture, "select", forgets_the_dog):
            results, gone = self.carry_out("put all blocks into the red bin", bench)
        self.assertEqual([r["ok"] for r in results], [True, True, False])
        self.assertEqual(gone, {"cat", "clock"})

    def test_cup_that_went_to_the_bin_empty_is_not_a_success(self):
        bench = Bench({"cat": (150, -100)})
        bench.drop = lambda bin_, block: {"picked": True, "dropped": True, "bin_error_mm": 1.0}
        bench.maybe_held = False
        results, gone = self.carry_out("put the cat into the red bin", bench)
        self.assertEqual((results[0]["ok"], results[0]["dropped"], gone), (False, False, set()))


if __name__ == "__main__":
    unittest.main()
