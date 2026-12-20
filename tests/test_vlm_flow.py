"""The model flow (main.py --vlm) without the model, the arm or the camera: the inventory and choosing by number."""
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
from team import vlm
from test_task_flow import BIN, Bench, Picture

LOOKS = {name: np.eye(8)[i] for i, name in enumerate(["cat", "dog", "clock", "gun", "apple"])}


def emb_of(names):
    return types.SimpleNamespace(numpy=lambda: np.stack([np.tile(LOOKS[n], (4, 1)) for n in names]))

class Board(Picture):
    """Stands in for main.Scene: blocks where the bench has them, CLIP looks by name, a bin on C only."""

    def __init__(self, bench, run, looks_like=None):
        super().__init__(bench, run)
        names = list(bench.blocks)
        for b in self.blocks:
            b["uv"] = b["xy"]
        self.emb = emb_of([(looks_like or {}).get(n, n) for n in names])
        self.bins = {"red": {**BIN}}

    def destination(self, task):
        kind, _, slot = task.destination.partition(":")
        if slot != "C":
            raise main.Failed(f"{slot} 位置上没有桶")
        return BIN


def fake_label(inv, scene, indexes, kind="label"):
    """What Inventory.label does, with the bench's names as the model's answer."""
    start = max(inv.entries, default=0) + 1
    emb = scene.emb.numpy()
    for n, i in zip(range(start, start + len(indexes)), indexes):
        name = scene.bench.name_at(scene.blocks[i]["xy"])
        inv.entries[n] = {"id": n, "xy": scene.blocks[i]["xy"], "state": "on board", "emb": emb[i], "label": {"object": name}}
        inv.at[n] = i
    inv.asked.append(kind)
    return 0.0


class LabelTest(unittest.TestCase):
    def test_one_request_per_block_with_the_face_in_four_turns(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        scene = Board(Bench({"cat": (150, -100), "dog": (189, -100)}), Path(tmp.name))
        scene.colors = [("yellow", 0.8), ("", 0.0)]  # found locally
        face, sent = np.arange(12, dtype=np.uint8).reshape(2, 2, 3), []

        def ask(content, log=None, kind=""):
            sent.append((kind, content))
            return {"id": 7, "object": "猫" if kind.endswith(" 1") else "狗"}, 1.0

        with patch.object(vlm, "face_image", lambda *a, **k: face), patch.object(vlm, "numbered", lambda *a: face), \
                patch.object(vlm, "_jpeg", lambda img: {"type": "image_url", "img": img}), patch.object(vlm, "ask", ask):
            inv = vlm.Inventory(Path(tmp.name), lambda path, img: None)
            inv.start(scene)
        self.assertEqual(sorted(kind for kind, _ in sent), ["label all 1", "label all 2"])
        for _, content in sent:
            images = [c["img"] for c in content if c["type"] == "image_url"]
            self.assertEqual(len(images), 4)
            for k, img in enumerate(images):  # 0, 90, 180, 270 deg clockwise
                np.testing.assert_array_equal(img, np.rot90(face, -k))
            self.assertEqual(content[-1]["text"], vlm.LABEL_PROMPT)
        self.assertEqual({n: (e["label"]["object"], e["label"]["cube_color"]) for n, e in inv.entries.items()},
                         {1: ("猫", "黄色"), 2: ("狗", "看不出")})


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.enterContext(patch.object(vlm.Inventory, "label", fake_label))

    def inventory(self, bench):
        inv = vlm.Inventory(self.run_dir, lambda path, img: None)
        inv.asked = []
        inv.start(Board(bench, self.run_dir))
        return inv

    def ids(self, inv, scene):
        """{entry name: the bench name of the block it was matched to}"""
        return {inv.name(n): scene.bench.name_at(scene.blocks[i]["xy"]) for n, i in inv.at.items()}

    def test_blocks_nobody_touched_are_found_by_place(self):
        bench = Bench({"cat": (150, -100), "dog": (189, -100)})
        inv = self.inventory(bench)
        bench.blocks["cat"] = (155, -97)  # nudged
        scene = Board(bench, self.run_dir)
        self.assertEqual(inv.update(scene), [])
        self.assertEqual(self.ids(inv, scene), {"cat": "cat", "dog": "dog"})
        self.assertEqual(inv.asked, ["label all"])

    def test_a_moved_block_is_found_by_its_looks(self):
        bench = Bench({"cat": (150, -100), "dog": (189, -100)})
        inv = self.inventory(bench)
        bench.blocks["cat"] = (100, -200)
        scene = Board(bench, self.run_dir)
        inv.update(scene)
        self.assertEqual(self.ids(inv, scene), {"cat": "cat", "dog": "dog"})

    def test_a_block_taken_away_is_missing_until_it_comes_back(self):
        bench = Bench({"cat": (150, -100), "dog": (189, -100)})
        inv = self.inventory(bench)
        cat = bench.blocks.pop("cat")
        inv.update(Board(bench, self.run_dir))
        self.assertEqual(inv.entries[1]["state"] if inv.name(1) == "cat" else inv.entries[2]["state"], "missing")
        bench.blocks["cat"] = cat
        scene = Board(bench, self.run_dir)
        self.assertEqual(inv.update(scene), [])
        self.assertEqual(self.ids(inv, scene), {"cat": "cat", "dog": "dog"})

    def test_a_new_block_is_labelled(self):
        bench = Bench({"cat": (150, -100)})
        inv = self.inventory(bench)
        bench.blocks["gun"] = (200, -150)
        self.assertEqual(inv.update(Board(bench, self.run_dir)), [2])
        self.assertEqual((inv.name(2), inv.asked), ("gun", ["label all", "label new"]))

    def test_another_block_at_the_same_place_is_not_taken_for_the_old_one(self):
        bench = Bench({"cat": (150, -100)})
        inv = self.inventory(bench)
        scene = Board(bench, self.run_dir, looks_like={"cat": "apple"})  # someone swapped it
        self.assertEqual(inv.update(scene), [2])
        self.assertEqual(inv.entries[1]["state"], "missing")


class ChooseTest(unittest.TestCase):
    THREE = {"cat": (150, -100), "dog": (189, -100), "clock": (150, -139)}

    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.enterContext(patch.object(vlm.Inventory, "label", fake_label))

    def carry_out(self, bench, answer, arm=True):
        inv = vlm.Inventory(self.run_dir, lambda path, img: None)
        inv.asked = []
        scene = Board(bench, self.run_dir)
        inv.start(scene)
        number = {inv.name(n): n for n in inv.entries}
        for job in answer.get("tasks", []):
            job["block_ids"] = [number.get(n, 99) for n in job["block_ids"]]
        inv.choose = lambda text, scene: {"seconds": 1.0, **answer}

        def look(name="scene"):
            return Board(bench, self.run_dir)

        look.empty = None

        def clear(frame, empty, model, info, block):
            return all(tuple(block["xy"]) != tuple(xy) for xy in bench.blocks.values())

        before = dict(bench.blocks)
        with patch("main.picker.spot_is_clear", clear), patch("main._box", lambda scene, block: [0, 0, 1, 1]):
            results = main.carry_out_vlm("指令", scene, look, inv, bench if arm else None)
        return results, set(before) - set(bench.blocks), inv

    def test_all_the_blocks_meant_go_in_order(self):
        bench = Bench(self.THREE)
        results, gone, inv = self.carry_out(bench, {"tasks": [{"block_ids": ["dog", "cat"], "bin": "Bin C"}]})
        self.assertEqual([r["ok"] for r in results], [True, True])
        self.assertEqual((bench.tried, gone), (["dog", "cat"], {"cat", "dog"}))
        self.assertEqual(sorted(e["state"] for e in inv.entries.values()), ["in Bin C", "in Bin C", "on board"])

    def test_nothing_meant_is_a_failed_instruction(self):
        with self.assertRaisesRegex(main.Failed, "没有手枪"):
            self.carry_out(Bench(self.THREE), {"tasks": [], "reason": "没有手枪"})

    def test_a_block_already_in_a_bin_fails_only_itself(self):
        bench = Bench(self.THREE)
        answer = {"tasks": [{"block_ids": ["cat"], "bin": "Bin C"}, {"block_ids": ["cat", "clock"], "bin": "Bin C"}]}
        results, gone, _ = self.carry_out(bench, answer)
        self.assertEqual([r["ok"] for r in results], [True, False, True])
        self.assertEqual((bench.tried, gone), (["cat", "clock"], {"cat", "clock"}))

    def test_no_bin_at_that_place_fails_without_moving(self):
        bench = Bench(self.THREE)
        results, gone, _ = self.carry_out(bench, {"tasks": [{"block_ids": ["dog"], "bin": "Bin D"}]})
        self.assertEqual((results[0]["ok"], bench.tried, gone), (False, [], set()))

    def test_a_failed_pick_goes_on_with_the_next_block(self):
        bench = Bench(self.THREE, {"cat": 2})
        results, gone, _ = self.carry_out(bench, {"tasks": [{"block_ids": ["cat", "dog"], "bin": "Bin C"}]})
        self.assertEqual([r["ok"] for r in results], [False, True])
        self.assertEqual(gone, {"dog"})

    def test_look_only_names_the_blocks_and_the_bin(self):
        results, gone, _ = self.carry_out(Bench(self.THREE), {"tasks": [{"block_ids": ["clock"], "bin": "Bin C"}]}, arm=False)
        self.assertEqual((results, gone), ([{"block": "2 clock", "box": [0, 0, 1, 1], "to": "Bin C"}], set()))


if __name__ == "__main__":
    unittest.main()
