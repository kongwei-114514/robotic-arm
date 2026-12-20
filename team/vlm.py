"""The large model's part of the model flow (skill vlm-sort).

Once per run the model labels every block, one request per block, all sent at
once: the block's top face seen straight from above, in four quarter turns. Then
every instruction is a text-only call that answers with block numbers and a bin
position. The model never gives coordinates: blocks are found and re-identified
locally (position, then CLIP image similarity), see Inventory.

qwen3.7-plus on Alibaba Bailian, OpenAI-compatible, thinking off. The key is
[api-key] qwen in config/local.toml (never committed, never printed). There is
no fallback: an API error is raised as it is, it means the network or the key
needs fixing.
"""
import base64
import datetime
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import blocks as blocks_mod
from . import calibration, config
from .recognize import face_image

MODEL = "qwen3.7-plus"  # 2026-12-19 comparison (doc/model_flow_plan.md): 9 of 10 blocks right, ~41 s, thinking off
# 2026-12-20, 4 saved photos: one request per block, all at once, ~6 s per photo and 28 of 36 blocks right;
# one request with the whole photo 20-25 s and 22-24 of 36 (doc/model_flow_plan.md).
URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
SLOTS = {"Loading Area": "loading", "Bin A": "A", "Bin C": "C", "Bin D": "D"}  # printed on the board -> team.bins
NAMES = {v: k for k, v in SLOTS.items()}
COLORS = {"red": "红色", "orange": "橙色", "yellow": "黄色", "green": "绿色", "blue": "蓝色", "purple": "紫色",
          "pink": "粉色", "white": "白色", "gray": "灰色"}  # team.recognize.cube_color, found locally
SAME_PLACE = 20.0  # mm: half a block (39 mm); a block nobody touched is found again within this
SAME_PLACE_LOOK = 0.75  # CLIP image similarity that confirms it is the same block at the same place
MOVED_LOOK = 0.85  # ... and that finds a block that was moved, by its looks alone
# Measured 2026-12-20 on 7 runs of 2026-12-17/19 (consecutive photos): the same block 0.82-0.99
# (33 pairs, all but one >= 0.945), two different blocks at most 0.82, median 0.60 (71 pairs).

LABEL_PROMPT = """上面四张图是机械臂工作台上同一个立方体方块（边长 39 mm）的顶面，从正上方看，依次顺时针转了 0°、90°、180°、270°。顶面大多贴着一张印有图片的卡片，也可能是纯色。方块是随手放的，所以原来的方向不一定是正的；照片也有点糊。图边上可能带到一点相邻的方块，以中间为准。

请给这个方块建一份档案。后面的程序要按指令里的各种说法找到它：具体名称、类别、用途、能不能吃、是否危险、属于哪类垃圾、颜色等。

要求：
1. 按卡片上画的东西回答，不要描述卡片本身。画的是汉堡，就是能吃的食物、属厨余垃圾；画的是狗，就是动物。不要写“卡片”“印刷品”“图片”“照片”“模型”“仿真”“用于训练”这类词。
2. 四张图里挑看起来最正、最完整、最合理的那张来认，upright 写它转的角度。倒着或侧着看的东西很容易认成别的。
3. 先写 detail，再写 object。detail 写那张图里实际看到的形状、部件和颜色；object 要和 detail 对得上。
4. object 尽量具体，分清相似的东西：哪种狗，苹果还是桃子，汉堡还是三明治。相机要写明是胶片相机还是数码相机：老式的、金属机身、带很多旋钮和过片扳手的是胶片相机。拿不准时，把其他可能写进 alternatives，并降低 confidence。不要猜品牌和型号。
5. tags 写 8–12 个中文词，都是指令里可能用来指它的说法：上位类别（如水果、宠物、武器、电子产品）、用途、特征、常见说法和同义词。只写确实成立的。
6. attributes 按画的东西判断：edible 能吃，dangerous 危险，weapon 武器，animal 动物，electronic 电子产品。
7. garbage 按北京生活垃圾分类，只能是：有害垃圾、可回收物、厨余垃圾、其他垃圾。
8. picture_colors 写图案的主要颜色。
9. 纯色、没有图案的方块，object 写“纯色方块”，tags 里写上它的颜色。

只输出一个 JSON 对象，不要输出其他文字。格式如下（内容只是示例，与本图无关）：
{"upright": 90, "detail": "两片交叉的银色金属刀刃，连着两个红色塑料环形手柄", "object": "剪刀", "object_en": "scissors",
 "alternatives": [], "confidence": 0.9, "tags": ["剪刀", "文具", "工具", "利器", "锋利", "金属", "办公用品", "手工"],
 "attributes": {"edible": false, "dangerous": true, "weapon": false, "animal": false, "electronic": false},
 "garbage": "可回收物", "picture_colors": ["红色", "银色"]}"""

CHOOSE_PROMPT = """你在指挥一台分拣方块的机械臂。台面上的方块档案和四个位置上的桶如下。
按北京生活垃圾分类，桶的颜色对应：红色 = 有害垃圾，蓝色 = 可回收物，绿色 = 厨余垃圾，灰色 = 其他垃圾。

方块档案（每行一块）：
{blocks}

桶：
{bins}

指令：{instruction}

请理解这条指令，选出要拿的方块编号，以及要放进哪个位置的桶。
- 只能选档案里的编号；位置只能是上面列出的有桶的位置。
- 一条指令可能对应多个方块（比如“所有动物”），全部列出，按拿的顺序。
- 一句话里说了几件事（比如“狗放进绿桶，猫放进红桶”），拆成几项，按说的顺序。
- 指令里说的是桶的颜色、垃圾类别，还是位置名，都换成位置名。
- 没有符合的方块，或者目的地不是这几个位置上的桶，tasks 留空，在 reason 里说明。

只输出一个 JSON 对象，不要输出其他文字：
{{"understanding": "……", "tasks": [{{"block_ids": [3, 5], "bin": "Bin A"}}], "reason": ""}}"""


def _client():
    import openai

    key = config.load_local().get("api-key", {}).get("qwen")
    if not key:
        raise SystemExit('no key: add  qwen = "sk-..."  under [api-key] in config/local.toml')
    return openai.OpenAI(api_key=key, base_url=URL, timeout=300, max_retries=0)


def _jpeg(img, width=None):
    import cv2

    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}}


_LOG_LOCK = threading.Lock()  # the requests of one labelling run at the same time


def ask(content, log=None, kind=""):
    """One call, thinking off, JSON back. `log`: a path to append the call to (images left out)."""
    started = time.time()
    r = _client().chat.completions.create(model=MODEL, messages=[{"role": "user", "content": content}],
                                          response_format={"type": "json_object"}, extra_body={"enable_thinking": False})
    text, seconds = r.choices[0].message.content or "", round(time.time() - started, 1)
    if log:
        sent = content if isinstance(content, str) else [c["text"] for c in content if c["type"] == "text"]
        with _LOG_LOCK, log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), "kind": kind, "seconds": seconds,
                                "usage": r.usage.model_dump() if r.usage else {}, "sent": sent, "answer": text},
                               ensure_ascii=False) + "\n")
    try:
        return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())), seconds
    except json.JSONDecodeError:
        raise ValueError(f"the model did not answer with JSON: {text[:200]}") from None


def numbered(frame, found, ids, model, info):
    """The photo with these blocks outlined and numbered."""
    import cv2

    out, top = frame.copy(), calibration.surface_z(blocks_mod.CONTACT_Z, info["led_to_tip_mm"])
    for n, b in zip(ids, found):
        face = np.rint(blocks_mod.top_face(model, *b["xy"], b["deg"], b["side"], top)).astype(np.int32)
        cv2.polylines(out, [face], True, (0, 255, 255), 3)
        at = (int(b["uv"][0]) - 14, int(b["uv"][1]) + 16)
        for thick, ink in ((9, (0, 0, 0)), (3, (0, 255, 255))):
            cv2.putText(out, str(n), at, cv2.FONT_HERSHEY_SIMPLEX, 1.4, ink, thick)
    return out


def _looks(a, b):
    """CLIP image similarity of two faces, (4, D) each (four quarter turns): best turn."""
    return float((a[0:1] @ b.T).max())


class Inventory:
    """The blocks of one run: what the model said about each, where it was last seen, what became of it.

    An entry: {"id", "xy", "label" (the model's answer for it), "state", "emb"}; state is
    "on board", "missing" (not in the last photo; taken back if it shows up again) or "in Bin C".
    `self.at[id]` is the block's index in the scene last matched.
    """

    def __init__(self, run, write_jpg):
        self.run, self.write_jpg = run, write_jpg
        self.entries, self.at = {}, {}
        self.log = run / "vlm.jsonl"

    def label(self, scene, indexes, kind="label"):
        """Ask the model about these blocks of the scene, one request per block, all at once. Returns the seconds.

        The blocks get the next numbers. Each request carries the block's top face seen straight from above
        (team.recognize.face_image takes out the tilt in the photo), turned by 0, 90, 180 and 270 deg: the card
        may lie any way round, and a turned picture is easily taken for something else (2026-12-20: an upside
        down camera for a microscope, a dog on its side for a cat). The cube's own colour is found locally.
        """
        start = max(self.entries, default=0) + 1
        ids = list(range(start, start + len(indexes)))
        found = [scene.blocks[i] for i in indexes]
        self.run.mkdir(parents=True, exist_ok=True)
        self.write_jpg(self.run / (f"numbered_{start}.jpg" if start > 1 else "numbered.jpg"),
                       numbered(scene.frame, found, ids, scene.model, scene.info))  # only for the record
        turns = []
        for n, b in zip(ids, found):
            face = face_image(scene.frame, b, scene.model, scene.info, size=200)
            turns.append([np.ascontiguousarray(np.rot90(face, -k)) for k in range(4)])  # clockwise
            self.write_jpg(self.run / f"crop_{n}.jpg", np.hstack(turns[-1]))

        def one(n, faces):
            content = []
            for k, face in enumerate(faces):
                content += [{"type": "text", "text": f"顺时针转 {90 * k}°："}, _jpeg(face)]
            content.append({"type": "text", "text": LABEL_PROMPT})
            return ask(content, self.log, f"{kind} {n}")[0]

        started = time.time()
        with ThreadPoolExecutor(len(ids)) as pool:
            said = list(pool.map(one, ids, turns))
        emb, colors = scene.emb.numpy(), getattr(scene, "colors", None)
        for n, i, answer in zip(ids, indexes, said):
            label = {k: v for k, v in answer.items() if k != "id"}
            if colors:
                label["cube_color"] = COLORS.get(colors[i][0], colors[i][0]) or "看不出"
            self.entries[n] = {"id": n, "xy": scene.blocks[i]["xy"], "state": "on board", "emb": emb[i], "label": label}
            self.at[n] = i
        return round(time.time() - started, 1)

    def start(self, scene):
        """The first look of a run: label every block. Returns the seconds the model took."""
        self.at = {}
        order = sorted(range(len(scene.blocks)), key=lambda i: (round(scene.blocks[i]["uv"][1] / 120), scene.blocks[i]["uv"][0]))
        if not order:
            return 0.0
        seconds = self.label(scene, order, "label all")
        self.save()
        return seconds

    def update(self, scene):
        """Find the entries in a new photo of the same run; blocks nobody knows are labelled. Returns the new ids."""
        emb = scene.emb.numpy() if scene.blocks else np.zeros((0, 4, 1))
        free = set(range(len(scene.blocks)))
        self.at = {}
        waiting = [e for e in self.entries.values() if e["state"] in ("on board", "missing")]
        for e in sorted(waiting, key=lambda e: e["state"] != "on board"):  # by place: nearest, if it looks the same
            near = [(np.linalg.norm(np.subtract(scene.blocks[i]["xy"], e["xy"])), i) for i in free]
            dist, i = min(near, default=(np.inf, None))
            if dist <= SAME_PLACE and _looks(e["emb"], emb[i]) >= SAME_PLACE_LOOK:
                self._seen(e, scene, emb, i, free)
        for e in waiting:  # moved: by looks alone
            if e["id"] in self.at:
                continue
            best = max(((_looks(e["emb"], emb[i]), i) for i in free), default=(0.0, None))
            if best[0] >= MOVED_LOOK:
                self._seen(e, scene, emb, best[1], free)
            else:
                e["state"] = "missing"
        new = []
        if free:
            start = max(self.entries, default=0) + 1
            print(f"  {len(free)} block(s) not in the inventory yet: asking the model about them", flush=True)
            self.label(scene, sorted(free), "label new")
            new = list(range(start, max(self.entries) + 1))
        self.save()
        return new

    def _seen(self, e, scene, emb, i, free):
        e.update(xy=scene.blocks[i]["xy"], state="on board", emb=emb[i])
        self.at[e["id"]] = i
        free.discard(i)

    def mark(self, n, state):
        self.entries[n]["state"] = state
        self.at.pop(n, None)
        self.save()

    def block(self, scene, n):
        """The scene's block for entry n, or None when it is not on the board (or not in this photo)."""
        i = self.at.get(n)
        return scene.blocks[i] if i is not None and self.entries[n]["state"] == "on board" else None

    def name(self, n):
        return self.entries[n]["label"].get("object", "?") if n in self.entries else "?"

    def captions(self, scene):
        """Text to write beside each block of the scene in the pictures."""
        out = [""] * len(scene.blocks)
        for n, i in self.at.items():
            out[i] = f"{n} {self.entries[n]['label'].get('object_en') or ''}".strip()
        return out

    def choose(self, instruction, scene):
        """Ask which blocks the instruction means. Returns the answer: {"understanding", "tasks", "reason"}."""
        lines = [json.dumps({"id": e["id"], **e["label"]}, ensure_ascii=False)
                 for e in self.entries.values() if e["state"] == "on board"]
        here = [f"- {NAMES.get(b['slot'], b['slot'])}：{b['color']}" for b in scene.bins.values()]
        prompt = CHOOSE_PROMPT.format(blocks="\n".join(lines) or "（台面上没有方块）", bins="\n".join(here) or "（没有找到桶）",
                                      instruction=instruction)
        answer, seconds = ask(prompt, self.log, "choose")
        answer["seconds"] = seconds
        return answer

    def save(self):
        self.run.mkdir(parents=True, exist_ok=True)
        keep = [{k: v for k, v in e.items() if k != "emb"} for e in self.entries.values()]
        (self.run / "inventory.json").write_text(json.dumps({"blocks": keep},
                                                            ensure_ascii=False, indent=1), encoding="utf-8")

    def describe(self):
        for e in self.entries.values():
            lab = e["label"]
            print(f"  {e['id']:>2} {lab.get('object', '?')} ({lab.get('confidence', '?')}) at {e['xy']}: "
                  f"{'、'.join(lab.get('tags', [])[:6])} | {lab.get('garbage', '')}", flush=True)
