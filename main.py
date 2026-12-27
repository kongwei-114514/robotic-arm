"""Tell the arm what to do, in Chinese or English.

  python main.py "把闹钟放进绿桶"                       # one instruction
  python main.py "把狗放进绿桶" "put the rose into bin C"   # several, one after the other
  python main.py                                      # ask for instructions until an empty line
  python main.py --look                               # only show what the camera sees, no motion
  python main.py --look "把闹钟放进绿桶"                 # also show which block and bin it would take, no motion
  python main.py --image photo.jpg --look "all animals"   # on a saved photo
  python main.py --vlm "把危险的东西放进有害垃圾桶"        # the large model reads the blocks and the instruction

Each time: photo -> find the blocks and bins -> match the instruction (CLIP) ->
pick -> drop -> photo. A block that did not come along is tried a second time.
With --vlm (skill vlm-sort) the large model labels every block once at the start
and picks the blocks by number for each instruction; see team/vlm.py.
Select the current calibration with --calibration or [bench] in config/local.toml.
Use --save-empty on the empty board to save this profile's reference photo.
Pictures, decisions and results go to runs/<date>/task_<time>/ and runs/trials.jsonl.
"""
import argparse
import datetime
import json
import sys
import threading
import time
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from team import ROOT, bins, blocks, calibration, camera, config, language, picker, robot, say, vlm
from team.recognize import Recognizer, choose, cube_color, face_image

TRIALS = ROOT / "runs" / "trials.jsonl"


class Failed(Exception):
    """This instruction cannot be completed; the next one can still be tried."""


class Scene:
    """What is on the bench in one picture."""

    def __init__(self, frame, empty, model, info, clip, previous=()):
        self.frame, self.model, self.info, self.clip = frame, model, info, clip
        self.blocks = blocks.find_blocks(frame, empty, model, info)
        if previous:
            self.blocks = blocks.stable_faces(self.blocks, previous)
        self.bins = bins.find(frame, model, info=info) if info.get("bins_calibrated", True) else {}
        self.emb = clip.images([face_image(frame, b, model, info) for b in self.blocks]) if self.blocks else None
        self.names = [n[0] for n in clip.name(self.emb)] if self.blocks else []
        changed = blocks.changed_mask(frame, empty, info.get("zone_px", blocks.ZONE_PX))
        self.colors = [cube_color(frame, b, [o for o in self.blocks if o is not b], model, info, changed)
                       for b in self.blocks]

    def describe(self, with_blocks=True):
        for b, (name, p), (color, _) in zip(self.blocks if with_blocks else [], self.names, self.colors):
            tcp = self.info.get("tool_center_in_flange_mm")
            lean = picker.lean_for(b["xy"], self.info["led_to_tip_mm"] - self.info["led_to_flange_mm"],
                                   offset=(0.0, 0.0) if tcp is not None else picker.TYPICAL_OFFSET,
                                   tool_center=tcp, push_to=self.info.get("pick_heights_mm", {}).get("push_to", picker.PUSH_TO))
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
        if "board_center_xy" in self.info:
            return np.asarray(self.info["board_center_xy"], dtype=float)
        board = blocks.top_z(self.info) - bins.BLOCK
        return self.model.to_plane(list(self.info["markers_at_calibration"].values()), board).mean(axis=0)

    def picture(self, chosen=()):
        import cv2

        out = bins.draw(self.frame, self.bins, self.model, self.info)
        captions = getattr(self, "captions", None) or [f"{n} {c}" for (n, _), (c, _) in zip(self.names, self.colors)]
        for b, caption in zip(self.blocks, captions):
            hit = any(b is c for c in chosen)
            face = np.rint(blocks.top_face(self.model, *b["xy"], b["deg"], b["side"], blocks.top_z(self.info, b))).astype(np.int32)
            cv2.polylines(out, [face], True, (0, 0, 255) if hit else (255, 200, 0), 6 if hit else 2)
            at = (int(b["uv"][0]) - 70, int(b["uv"][1]))
            for thick, ink in ((5, (0, 0, 0)), (2, (255, 255, 255))):
                cv2.putText(out, caption, at, 0, 0.7, ink, thick)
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
            if count == 1:
                raise
            print(f"  {exc}", flush=True)
            if arm.maybe_held:  # let go: a block that drops does no harm
                arm.recover()
            result, scene = {"ok": False, "reason": str(exc)}, look("again")
        results.append({"block": name, "score": round(score, 2), **result})
        if len(results) >= count:
            return results
        if not result["ok"]:
            failed.append(block["xy"])  # leave it, go on with the others


def carry_out_vlm(text, scene, look, inv, arm=None, record=None):
    """One instruction, the large model choosing by number (skill vlm-sort). Returns a list of results (one per block).

    `inv` (team.vlm.Inventory) must match `scene`; it is kept up to date with every new picture.
    """
    say("问千问：选哪几块、放进哪个桶……")
    answer = inv.choose(text, scene)
    print(f"  model ({answer['seconds']} s): {answer.get('understanding', '')}", flush=True)
    if record is not None:
        record.update(understanding=answer.get("understanding", ""), model_seconds=answer["seconds"])
    jobs = [j for j in answer.get("tasks") or [] if j.get("block_ids")]
    if not jobs:
        raise Failed(answer.get("reason") or "没有符合的方块")
    results = []
    for job in jobs:
        task = types.SimpleNamespace(destination=f"slot:{vlm.SLOTS.get(job.get('bin'), job.get('bin'))}")
        for n in job["block_ids"]:
            name, block = f"{n} {inv.name(n)}", inv.block(scene, n)
            if block is None:
                print(f"  -> {name}: not on the board in this picture", flush=True)
                results.append({"block": name, "ok": False, "reason": "照片里对不上这一块"})
                continue
            scene.captions = inv.captions(scene)
            camera.write_jpg(scene.run / f"decision_{len(results) + 1}.jpg", scene.picture([block]))
            print(f"  -> {name} at {block['xy']} -> {job.get('bin')}", flush=True)
            if arm is None:
                try:
                    scene.destination(task)
                    results.append({"block": name, "box": _box(scene, block), "to": job.get("bin")})
                except Failed as exc:
                    results.append({"block": name, "ok": False, "reason": str(exc)})
                continue
            try:
                result, scene, _ = _move(arm, scene, look, task, block)
            except (Failed, picker.Unreachable) as exc:
                print(f"  {exc}", flush=True)
                if arm.maybe_held:  # let go: a block that drops does no harm
                    arm.recover()
                result, scene = {"ok": False, "reason": str(exc)}, look("again")
            if result["ok"]:
                inv.mark(n, f"in {job.get('bin')}")
            inv.update(scene)
            results.append({"block": name, **result})
    return results


class _Background(threading.Thread):
    """Run fn(*args) now; .result() waits for it and raises what it raised."""

    def __init__(self, fn, *args):
        super().__init__(daemon=True)
        self.fn, self.args, self.out, self.exc = fn, args, None, None
        self.start()

    def run(self):
        try:
            self.out = self.fn(*self.args)
        except BaseException as exc:  # handed to the main thread
            self.exc = exc

    def result(self):
        self.join()
        if self.exc:
            raise self.exc
        return self.out


def _apart(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def _box(scene, block):
    """Bounding box of the block's outline in the picture: [x0, y0, x1, y1]."""
    top = blocks.top_z(scene.info, block)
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
            if isinstance(exc, robot.Blocked):
                raise
            print(f"  {exc}", flush=True)
            if hasattr(arm, "log"):
                arm.log("pick_failed", error=str(exc), attempt=attempt)
            arm.recover()
            touched, result = False, {"picked": False, "reason": str(exc)}
        try:
            if touched and isinstance(where, dict):
                if isinstance(arm, picker.Picker):
                    arm.drop_reference = scene.frame
                result = arm.drop(where, block)
            elif touched:
                arm.place(where)
                result = {"picked": True, "dropped": True}
        except RuntimeError as exc:  # e.g. a move refused before it started: let go, give up only this block
            if isinstance(exc, robot.Blocked):
                raise
            print(f"  {exc}", flush=True)
            arm.recover()
            raise Failed(str(exc)) from None
        before = scene.frame
        scene = look(f"after_{attempt}")
        ok = bool(result.get("dropped"))
        if ok and isinstance(where, dict):  # is the pick place empty, or did the cup go to the bin without the block?
            ok = picker.spot_is_clear(scene.frame, look.empty, scene.model, scene.info, block)
            if scene.info and scene.info.get("white_board_faces") and scene.info.get("bin_layout"):
                evidence = picker.check_transfer(before, scene.frame, scene.model, scene.info, block, where, scene.blocks)
                result.update(evidence)
                ok = ok and not evidence["source_occupied"] and (result.get("release_confirmed") or evidence["bin_changed"])
                arm.log("transfer_check", destination=where["slot"], confirmed=ok, **evidence)
                if not ok:
                    result["reason"] = "原位置附近仍有方块" if evidence["source_occupied"] else "画面未确认投放成功"
            result.update(picked=ok, dropped=ok)
        elif ok:
            spot = min((_apart(b["xy"], where) for b in scene.blocks), default=np.inf)
            result["off_mm"] = round(spot, 1)
            ok = spot < 15
        result.update(ok=ok, attempts=attempt, seconds=round(time.time() - started, 1))
        if ok or attempt == 2 or result.get("source_occupied") is False:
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
    ap.add_argument("--calibration", type=Path, help="override [bench].calibration for this run")
    ap.add_argument("--empty", type=Path, help="override the empty-board photo for this run")
    ap.add_argument("--save-empty", action="store_true", help="the board is empty now: save it as the reference")
    ap.add_argument("--port")
    ap.add_argument("--vlm", action="store_true", help="the large model labels the blocks and reads the instructions (skill vlm-sort)")
    args = ap.parse_args()
    profile = config.active_calibration(args.calibration)
    model, info = calibration.load(profile)
    empty_path = config.reference_photo(profile, info, args.empty)
    say(f"工作台标定 {profile}，空台面照片 {empty_path}")
    if args.save_empty:
        if empty_path.resolve() == profile.resolve():
            ap.error("空台面照片不能覆盖标定文件，请检查 --empty 和 background。")
    else:
        if any(info.get(key) is None for key in ("led_to_tip_mm", "led_to_flange_mm")):
            ap.error(f"标定文件 {profile} 缺少工具尺寸，请核对 led_to_tip_mm 和 led_to_flange_mm。")
        if not empty_path.is_file():
            ap.error(f"缺少空台面照片 {empty_path}。请清空台面后用 --save-empty 拍摄，或用 --empty 指定照片。")
        if not (args.look or args.image):
            missing = calibration.missing_motion_settings(info)
            if missing:
                ap.error(f"工作台缺少实机参数 {', '.join(missing)}。请先核对本机示教数据，可用 --look 检查画面。")

    with (nullcontext() if args.image else camera.Camera()) as cam:
        if args.save_empty:
            frame = camera.imread_unicode(args.image) if args.image else cam.frame()
            print("saved", camera.write_jpg(empty_path, frame))
            return
        run_session(args, profile, model, info, empty_path, cam)


def run_session(args, profile, model, info, empty_path, cam):
    take = cam.frame if cam is not None else lambda: camera.imread_unicode(args.image)
    say("加载 CLIP 模型……")
    clip = Recognizer()
    run = camera.run_dir() / f"task_{datetime.datetime.now():%H%M%S}"

    run.mkdir(parents=True, exist_ok=True)
    (run / "calibration_used.json").write_text(
        json.dumps(dict(profile=str(profile), background=str(empty_path), calibration=info), ensure_ascii=False, indent=2),
        encoding="utf-8")

    def look(name="scene"):
        say("拍照，找方块和桶……")
        previous = []
        frame = take()
        if cam is not None and info.get("white_board_faces"):
            for _ in range(2):
                previous.append(blocks.find_blocks(frame, look.empty, model, info))
                frame = cam.frame(flush=1)
        scene = Scene(frame, look.empty, model, info, clip, previous)
        scene.run = run / f"{look.n:02d}"
        camera.write_jpg(scene.run / f"{name}.jpg", scene.frame)
        return scene

    look.empty, look.n = camera.imread_unicode(empty_path), 1
    scene = look()
    scene.describe(with_blocks=not args.vlm)
    inv = labelling = None
    if args.vlm:
        inv = vlm.Inventory(run, camera.write_jpg)
    else:
        camera.write_jpg(scene.run / "seen.jpg", scene.picture())

    def labelled():
        """Wait for the model's first look at the board (once)."""
        nonlocal labelling
        if labelling is None:
            return
        if labelling.is_alive():
            say("等千问看完图……")
        seconds, labelling = labelling.result(), None
        print(f"  the model labelled {len(inv.entries)} block(s) in {seconds} s:", flush=True)
        inv.describe()
        scene.captions = inv.captions(scene)
        camera.write_jpg(scene.run / "seen.jpg", scene.picture())

    arm = mc = None
    motion_ready = False
    queue, ask = list(args.instructions), not args.instructions and not args.look and not args.image
    def start_labelling():
        say("千问在给方块打标签，每块一个请求同时发（约 6 秒）……")
        return _Background(inv.start, scene)

    try:
        if inv and not info.get("start_checks"):
            labelling = start_labelling()
        if not (args.look or args.image):
            say("连接机械臂，检查起始位置……")
            mc = robot.connect(args.port)
            arm = picker.Picker(mc, take, scene.run, info, model=model)
            arm.check_start()
            motion_ready = True
            arm.hub()
        if inv and labelling is None:
            labelling = start_labelling()
        while queue or ask:
            labelled()
            if ask and info.get("hub_angles"):
                say("实机模式。请在工作区外操作，按回车执行，Ctrl+C 中止。")
            text = queue.pop(0) if queue else input("\n指令（直接回车结束）：").strip()
            if not text:
                break
            print(f"\n[{look.n}] {text}", flush=True)
            if arm:
                if inv and info.get("hub_angles"):
                    # The interactive prompt may have been idle for a while.
                    arm.check_start()
                    scene = look("before")
                    inv.update(scene)
                arm.run = scene.run
            record = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "text": text, "run": scene.run.name}
            if inv:
                record["flow"] = "vlm"
            try:
                if inv:
                    record["results"] = carry_out_vlm(text, scene, look, inv, arm, record)
                else:
                    record["results"] = carry_out(text, scene, look, arm)
                record["ok"] = all(r.get("ok", True) for r in record["results"])
            except (language.Refused, ValueError, Failed, picker.Unreachable) as exc:
                print(f"  不执行：{exc}")
                if arm and arm.maybe_held:  # let go and go on with the next instruction
                    arm.recover()
                record.update(ok=False, refused=str(exc))
            print(f"  result: {json.dumps(record.get('results', record.get('refused')), ensure_ascii=False)}", flush=True)
            with (run / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if arm:
                with TRIALS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**record, "session": run.name}, ensure_ascii=False) + "\n")
                look.n += 1
                scene = look()
                if inv:
                    inv.update(scene)
                    scene.captions = inv.captions(scene)
                    left = [f"{e['id']} {inv.name(e['id'])}" for e in inv.entries.values() if e["state"] == "on board"]
                    say("台面上还有：" + ("、".join(left) or "没有方块了"))
        labelled()  # --look without instructions: still show what the model saw
    except BaseException as exc:
        if mc and motion_ready:
            mc.stop()
            robot.pump_off(mc)  # a block that drops does no harm
            if arm:
                arm.log("stopped", reason=type(exc).__name__)
            print("STOPPED, pump off")
        raise
    finally:
        if mc:
            mc._serial_port.close()
        print(f"log -> {run.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
