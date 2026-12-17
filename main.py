"""Tell the arm what to do, in Chinese or English.

  python main.py "把闹钟放进绿桶"                       # one instruction
  python main.py "把狗放进绿桶" "put the rose into bin C"   # several, one after the other
  python main.py                                      # ask for instructions until an empty line
  python main.py --look                               # only show what the camera sees, no motion
  python main.py --look "把闹钟放进绿桶"                 # also show which block and bin it would take, no motion
  python main.py --image photo.jpg --look "all animals"   # on a saved photo

Each time: photo -> find the blocks and bins -> match the instruction (CLIP) ->
pick -> drop -> photo. A block that did not come along is tried a second time.
Needs data/captures/empty_board.jpg (save one with --save-empty when the board
is empty). Pictures, decisions and results go to runs/<date>/task_<time>/ and
runs/trials.jsonl.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

from team import ROOT, bins, blocks, calibration, camera, language, picker, robot
from team.recognize import Recognizer, choose, cube_color, face_image

EMPTY = ROOT / "data" / "captures" / "empty_board.jpg"
TRIALS = ROOT / "runs" / "trials.jsonl"


class Failed(Exception):
    """This instruction cannot be completed; the next one can still be tried."""


class Scene:
    """What is on the bench in one picture."""

    def __init__(self, frame, empty, model, info, clip):
        self.frame, self.model, self.info, self.clip = frame, model, info, clip
        self.blocks = blocks.find_blocks(frame, empty, model, info)
        self.bins = bins.find(frame, model)
        self.emb = clip.images([face_image(frame, b, model, info) for b in self.blocks]) if self.blocks else None
        self.names = [n[0] for n in clip.name(self.emb)] if self.blocks else []
        changed = blocks.changed_mask(frame, empty)
        self.colors = [cube_color(frame, b, [o for o in self.blocks if o is not b], model, info, changed)
                       for b in self.blocks]

    def describe(self):
        for b, (name, p), (color, _) in zip(self.blocks, self.names, self.colors):
            lean = picker.lean_for(b["xy"], self.info["led_to_tip_mm"] - self.info["led_to_flange_mm"])
            how = "OUT OF REACH" if lean is None else "pick upright" if lean == 0 else f"pick leaning {-lean:.0f} deg"
            print(f"  block: {name} ({p:.0%}), cube {color or '?'}, at {b['xy']} mm, {how}")
        for b in self.bins.values():
            print(f"  bin:   {b['color']} on {b['slot']}, at {b['center']} mm")

    def select(self, task):
        """Blocks meant by the task, best first."""
        if not self.blocks:
            raise Failed("台面上没有找到方块")
        scores = self.clip.score(self.emb, task.target, task.members) if task.target else np.ones(len(self.blocks))
        picked = choose(task, self.blocks, scores, self.colors)
        print("  scores: " + ", ".join(f"{n[0]} {s:.2f}" for n, s in zip(self.names, scores)))
        if not picked:
            raise Failed(f"没有方块符合：{task.target or task.color}")
        return [(self.blocks[i], self.names[i][0], float(scores[i])) for i in picked]

    def destination(self, task):
        """A bin dict, or [x, y] on the board."""
        kind, _, name = task.destination.partition(":")
        if kind == "bin":
            if name not in self.bins:
                raise Failed(f"画面里没有找到{language.COLORS[name]}桶")
            return self.bins[name]
        if kind == "slot":
            for b in self.bins.values():
                if b["slot"] == name:
                    return b
            raise Failed(f"{name} 位置上没有桶")
        board = calibration.surface_z(blocks.CONTACT_Z, self.info["led_to_tip_mm"]) - bins.BLOCK
        return self.model.to_plane(list(self.info["markers_at_calibration"].values()), board).mean(axis=0)

    def picture(self, chosen=()):
        import cv2

        out = bins.draw(self.frame, self.bins, self.model)
        for b, (name, p), (color, _) in zip(self.blocks, self.names, self.colors):
            hit = any(b is c for c in chosen)
            face = np.rint(blocks.top_face(self.model, *b["xy"], b["deg"], b["side"], calibration.surface_z(
                blocks.CONTACT_Z, self.info["led_to_tip_mm"]))).astype(np.int32)
            cv2.polylines(out, [face], True, (0, 0, 255) if hit else (255, 200, 0), 6 if hit else 2)
            at = (int(b["uv"][0]) - 70, int(b["uv"][1]))
            for thick, ink in ((5, (0, 0, 0)), (2, (255, 255, 255))):
                cv2.putText(out, f"{name} {color}", at, 0, 0.7, ink, thick)
        return out


def carry_out(text, scene, look, arm=None):
    """One instruction. `look()` takes a new picture -> Scene. Returns a list of results (one per block)."""
    task = language.parse(text)
    print(f"  task: {task.target or task.color or 'any'} {'/'.join(task.relation)} {'(all)' if task.all else ''} -> {task.destination or '(no destination)'}")
    results, count, failed = [], 1, []
    while True:
        try:
            chosen = [c for c in scene.select(task) if all(_apart(c[0]["xy"], xy) > bins.BLOCK / 2 for xy in failed)]
        except Failed:
            if not results:
                raise
            chosen = []
        if not chosen:  # fewer than were chosen at the start
            return [*results, {"ok": False, "reason": "剩下的方块里没有符合的了"}]
        if not results:
            count = len(chosen) if task.all else 1
        shown = [c[0] for c in (chosen if task.all else chosen[:1])]
        camera.write_jpg(scene.run / f"decision_{len(results) + 1}.jpg", scene.picture(shown))
        for block, name, score in (chosen if task.all else chosen[:1]):
            print(f"  -> {name} ({score:.2f}) at {block['xy']}")
        if not task.destination or arm is None:
            if task.destination:
                where = scene.destination(task)
                print(f"  -> to {where if isinstance(where, dict) else where.round(1).tolist()}")
            return [{"block": n, "score": round(s, 2), "box": _box(scene, b)} for b, n, s in (chosen if task.all else chosen[:1])]
        block, name, score = chosen[0]
        try:
            result, scene, block = _move(arm, scene, look, task, block)
        except (Failed, picker.Unreachable) as exc:
            if arm.maybe_held or count == 1:
                raise
            print(f"  {exc}", flush=True)
            result, scene = {"ok": False, "reason": str(exc)}, look("again")
        results.append({"block": name, "score": round(score, 2), **result})
        if len(results) >= count:
            return results
        if not result["ok"]:
            failed.append(block["xy"])  # leave it, go on with the others


def _apart(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def _box(scene, block):
    """Bounding box of the block's outline in the picture: [x0, y0, x1, y1]."""
    top = calibration.surface_z(blocks.CONTACT_Z, scene.info["led_to_tip_mm"])
    p = blocks.cube_outline(scene.model, *block["xy"], block["deg"], block["side"], top)
    return [*np.floor(p.min(axis=0)).astype(int).tolist(), *np.ceil(p.max(axis=0)).astype(int).tolist()]


def _move(arm, scene, look, task, block):
    """Pick `block` and bring it to the task's destination, with one retry. Returns (result, new Scene, block)."""
    started = time.time()
    for attempt in (1, 2):
        where = scene.destination(task)
        result = {"picked": False}
        try:
            touched = arm.pick(block)
            if not touched:
                arm.hub()
        except (picker.Unreachable, RuntimeError) as exc:
            if arm.maybe_held or isinstance(exc, robot.Blocked):
                raise
            print(f"  {exc}", flush=True)
            arm.recover()
            touched, result = False, {"picked": False, "reason": str(exc)}
        if touched and isinstance(where, dict):
            result = arm.drop(where, block)
        elif touched:
            arm.place(where)
            result = {"picked": True, "dropped": True}
        scene = look(f"after_{attempt}")
        ok = bool(result.get("dropped"))
        if ok and isinstance(where, dict):  # is the pick place empty, or did the cup go to the bin without the block?
            ok = picker.spot_is_clear(scene.frame, look.empty, scene.model, scene.info, block)
            result.update(picked=ok, dropped=ok)
        elif ok:
            spot = min((_apart(b["xy"], where) for b in scene.blocks), default=np.inf)
            result["off_mm"] = round(spot, 1)
            ok = spot < 15
        result.update(ok=ok, attempts=attempt, seconds=round(time.time() - started, 1))
        if ok or attempt == 2:
            return result, scene, block
        print("  没有成功，重新定位再试一次", flush=True)
        spots = [block["xy"], where] if "off_mm" in result else [block["xy"]]  # it stands at one of these, whatever CLIP calls it now
        dist, near = min(((_apart(b["xy"], s), i) for i, b in enumerate(scene.blocks) for s in spots), default=(np.inf, 0))
        if dist > bins.BLOCK / 2:
            return result, scene, block
        block = scene.blocks[near]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instructions", nargs="*")
    ap.add_argument("--look", action="store_true", help="no motion, the arm is not even connected")
    ap.add_argument("--image", type=Path, help="use this photo instead of the camera (implies --look)")
    ap.add_argument("--empty", type=Path, default=EMPTY, help="photo of the empty board")
    ap.add_argument("--save-empty", action="store_true", help="the board is empty now: save it as the reference")
    ap.add_argument("--port")
    args = ap.parse_args()

    model, info = calibration.load()
    cam = None if args.image else camera.Camera().open()
    take = (lambda: camera.imread_unicode(args.image)) if args.image else cam.frame
    if args.save_empty:
        print("saved", camera.write_jpg(EMPTY, take()))
        return
    if not args.empty.exists():
        raise SystemExit(f"no photo of the empty board ({args.empty}): clear the board and run --save-empty")
    clip = Recognizer()
    run = camera.run_dir() / f"task_{datetime.datetime.now():%H%M%S}"

    def look(name="scene"):
        scene = Scene(take(), look.empty, model, info, clip)
        scene.run = run / f"{look.n:02d}"
        camera.write_jpg(scene.run / f"{name}.jpg", scene.frame)
        return scene

    look.empty, look.n = camera.imread_unicode(args.empty), 1
    scene = look()
    scene.describe()
    camera.write_jpg(scene.run / "seen.jpg", scene.picture())
    arm = mc = None
    if not (args.look or args.image):
        mc = robot.connect(args.port)
        arm = picker.Picker(mc, take, scene.run, info)
        arm.hub()
    queue, ask = list(args.instructions), not args.instructions and not args.look and not args.image
    try:
        while queue or ask:
            text = queue.pop(0) if queue else input("\n指令（直接回车结束）：").strip()
            if not text:
                break
            print(f"\n[{look.n}] {text}", flush=True)
            if arm:
                arm.run = scene.run
            record = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "text": text, "run": scene.run.name}
            try:
                record["results"] = carry_out(text, scene, look, arm)
                record["ok"] = all(r.get("ok", True) for r in record["results"])
            except (language.Refused, ValueError, Failed, picker.Unreachable) as exc:
                print(f"  不执行：{exc}")
                if arm and arm.maybe_held:
                    raise
                record.update(ok=False, refused=str(exc))
            print(f"  result: {json.dumps(record.get('results', record.get('refused')), ensure_ascii=False)}", flush=True)
            with (run / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if arm:
                with TRIALS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**record, "session": run.name}, ensure_ascii=False) + "\n")
                look.n += 1
                scene = look()
    except BaseException as exc:
        if mc:
            mc.stop()
            arm.log("stopped", reason=repr(exc), maybe_held=arm.maybe_held)
            if arm.maybe_held:
                print("STOPPED with a block possibly held: pump left ON. Hold the block, then: python scripts/arm_cli.py pump off")
            else:
                robot.pump_off(mc)
                print("STOPPED, pump off")
        raise
    finally:
        if mc:
            mc._serial_port.close()
        if cam:
            cam.close()
        print(f"log -> {run.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
