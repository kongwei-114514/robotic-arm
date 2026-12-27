"""Ask vision-language models about a bench photo and compare their answers. No arm, no camera.

  python scripts/vlm_compare.py --scene photo.jpg --probe deepseek:deepseek-flash qwen:qwen3.7-plus
      can each model see at all? (one block close-up, one sentence back)
  python scripts/vlm_compare.py --scene photo.jpg --empty empty.jpg \
      deepseek:deepseek-flash qwen:qwen3.7-plus [--repeat 3] [--task labels|instructions] [--no-thinking]
  python scripts/vlm_compare.py --scene photo.jpg --centers "1027,455;815,595" qwen:qwen3.7-plus
      number the blocks at these pixels instead of finding them (e.g. more than 8 touching blocks)

A model is `provider:model-id`; providers and their endpoints are in PROVIDERS,
the keys in config/local.toml under [api-key] (never committed). Models run in
parallel, the repeats of one model one after the other.

The blocks are numbered in the picture (found locally, or at --centers); the model
answers by number, so its words can be matched to the local mm positions.
--task labels asks for rich labels per block (what it is, tags, attributes);
--task instructions also asks which blocks four vague instructions mean.
Answers, timing and token use go to runs/<date>/vlm_<time>/answers.jsonl.
"""
import argparse
import base64
import datetime
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, bins, blocks, calibration, camera, config  # noqa: E402
from team.recognize import face_image  # noqa: E402

PROVIDERS = {  # name in [api-key] -> OpenAI-compatible endpoint
    "deepseek": "https://api.deepseek.com",
    "glm": "https://open.bigmodel.cn/api/paas/v4",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",  # Alibaba Bailian, also serves Kimi, GLM, MiniMax
}
NO_THINKING = {  # request fields that switch thinking off
    "deepseek": {"thinking": {"type": "disabled"}},
    "qwen": {"enable_thinking": False},
}

INSTRUCTIONS = [
    "把危险物品放进有害垃圾桶",
    "把能吃的东西放进厨余垃圾桶",
    "把所有动物放进蓝色的桶",
    "把没有图案的纯色方块放进其他垃圾桶",
]

SETTING = """这是机械臂工作台的俯视照片。木板上有若干个边长 39 mm 的立方体方块，顶面大多贴着一张图片卡片，也可能是纯色。
每个方块已经标了数字编号。后面附有每个编号方块顶面的放大图（如果有；放大图边上可能带到相邻的方块，以中间那块为准）。
台面四个白色方格上印着位置名：Loading Area、Bin A、Bin C、Bin D，上面可能放着垃圾桶。"""

PROMPT_LABELS = SETTING + """

请给每个编号方块打标签。目的：后面的程序要能按各种说法找到它——具体名称、类别、用途、颜色、是否危险、能不能吃、属于哪类垃圾等。
要求：
- object 尽量具体，分清相似的东西（比如是哪种狗、哪种相机、苹果还是桃子）。
- 卡片上如果有文字，照抄到 text_on_card。
- tags 至少 8 个，覆盖不同角度：上位类别、用途、材质、外观特征、常见场景、安全性、可食用性等。只写确实成立的。
- 拿不准的写进 alternatives，并降低 confidence，不要编造。
- 垃圾分类按中国（北京）标准：有害垃圾、可回收物、厨余垃圾、其他垃圾。
还要回答：照片里有没有没被编号的方块；四个位置上各是什么颜色的桶（没有写 none）；画面里有没有人手。

只输出一个 JSON 对象，不要输出其他文字，格式如下（示例内容与本图无关）：
{
  "blocks": [{"id": 1, "object": "金鱼", "object_en": "goldfish", "detail": "一条橙色金鱼在水中游动的照片",
              "text_on_card": "", "main_colors": ["橙", "白"], "cube_color": "白", "category": "动物",
              "hypernyms": ["鱼", "宠物", "观赏动物"], "tags": ["水生动物", "宠物", "观赏鱼", "活物", "橙色", "鱼缸", "不可食用", "无危险"],
              "attributes": {"edible": false, "dangerous": false, "living_thing": true, "electronic": false, "weapon": false},
              "garbage": "其他垃圾", "alternatives": ["锦鲤"], "confidence": 0.9}],
  "unnumbered_blocks": 0,
  "bins": [{"slot": "Loading Area", "color": "red"}, {"slot": "Bin A", "color": "blue"}, {"slot": "Bin C", "color": "green"}, {"slot": "Bin D", "color": "gray"}],
  "hand_in_view": false
}"""

PROMPT_INSTRUCTIONS = SETTING + """
按中国（北京）生活垃圾分类：红色桶 = 有害垃圾，蓝色桶 = 可回收物，绿色桶 = 厨余垃圾，灰色桶 = 其他垃圾。

请完成：
1. 每个编号方块：顶面是什么（尽量具体，分清相似的东西，比如猫和狗、苹果和西红柿），方块本身的颜色，类别和标签（例如手枪：武器、危险），属于哪类垃圾。
2. 照片里有没有没被编号的方块。
3. 四个位置上各是什么颜色的桶（没有桶写 none）。
4. 画面里有没有人手。
5. 对下面每条指令：说明你的理解，选出要拿的方块编号（可以多个，没有就空列表），以及放进哪个位置的桶。

指令：
{instructions}

只输出一个 JSON 对象，不要输出其他文字，格式如下：
{{
  "blocks": [{{"id": 1, "object": "苹果", "object_en": "apple", "detail": "一个红苹果的照片", "cube_color": "白", "category": "水果", "tags": ["食物", "水果"], "garbage": "厨余垃圾", "confusable_with": "西红柿", "confidence": 0.9}}],
  "unnumbered_blocks": 0,
  "bins": [{{"slot": "Loading Area", "color": "red"}}, {{"slot": "Bin A", "color": "blue"}}, {{"slot": "Bin C", "color": "green"}}, {{"slot": "Bin D", "color": "gray"}}],
  "hand_in_view": false,
  "tasks": [{{"instruction": "……", "understanding": "……", "block_ids": [1], "bin_slot": "Bin C"}}]
}}"""


def jpeg_url(img, width=None):
    import cv2

    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def numbered(frame, found, model, info):
    """The photo with each block numbered 1..n (and its top face outlined when it was found locally)."""
    import cv2
    import numpy as np

    out = frame.copy()
    for i, b in enumerate(found, 1):
        if "xy" in b:
            top = blocks.top_z(info, b)
            face = np.rint(blocks.top_face(model, *b["xy"], b["deg"], b["side"], top)).astype(np.int32)
            cv2.polylines(out, [face], True, (0, 255, 255), 3)
        at = (int(b["uv"][0]) - 14, int(b["uv"][1]) + 16)
        for thick, ink in ((9, (0, 0, 0)), (3, (0, 255, 255))):
            cv2.putText(out, str(i), at, cv2.FONT_HERSHEY_SIMPLEX, 1.4, ink, thick)
    return out


def square_crop(frame, uv, size=200):
    u, v, h = int(uv[0]), int(uv[1]), size // 2
    return frame[max(v - h, 0):v + h, max(u - h, 0):u + h].copy()


def client_for(provider):
    import openai

    keys = config.load_local().get("api-key", {})
    if provider not in keys:
        raise SystemExit(f"no key for {provider}: add it under [api-key] in config/local.toml")
    return openai.OpenAI(api_key=keys[provider], base_url=PROVIDERS[provider], timeout=400, max_retries=1)


def ask(spec, content, thinking=True):
    """(text, seconds, usage dict) or raises."""
    provider, _, model_id = spec.partition(":")
    extra = {} if thinking else NO_THINKING.get(provider, {})
    started = time.time()
    r = client_for(provider).chat.completions.create(model=model_id, messages=[{"role": "user", "content": content}],
                                                     extra_body=extra or None)
    usage = r.usage.model_dump() if r.usage else {}
    return r.choices[0].message.content or "", round(time.time() - started, 1), usage


def parse_json(text):
    """(dict or None, clean): clean means the answer was nothing but the JSON object."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(s), s == text.strip()
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        try:
            return (json.loads(s[a:b + 1]), False) if a >= 0 else (None, False)
        except json.JSONDecodeError:
            return None, False


def probe(specs, crop):
    content = [{"type": "image_url", "image_url": {"url": jpeg_url(crop)}},
               {"type": "text", "text": "这张图片上印着什么？用一句中文回答。"}]
    for spec in specs:
        try:
            text, secs, usage = ask(spec, content)
            print(f"{spec}: {secs}s, {usage.get('prompt_tokens')} in / {usage.get('completion_tokens')} out -> {text.strip()[:120]}")
        except Exception as exc:  # report and go on with the next model
            print(f"{spec}: {type(exc).__name__}: {str(exc)[:200]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="provider:model-id")
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, help="override [bench].calibration for this photo")
    ap.add_argument("--empty", type=Path, help="override the empty-board photo for this run")
    ap.add_argument("--centers", help='"u,v;u,v;..." pixel centers of the blocks, instead of finding them')
    ap.add_argument("--task", choices=("labels", "instructions"), default="labels")
    ap.add_argument("--probe", action="store_true", help="only check that each model can see")
    ap.add_argument("--dry", action="store_true", help="only save the numbered picture and the close-ups, ask nobody")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-crops", action="store_true", help="send only the numbered overview")
    ap.add_argument("--no-thinking", action="store_true", help="switch thinking off where the provider allows it")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show each answer as it comes, also when the output is piped

    profile = config.active_calibration(args.calibration)
    model, info = calibration.load(profile)
    frame = camera.imread_unicode(args.scene)
    if args.centers:
        found = [{"uv": [float(v) for v in p.split(",")]} for p in args.centers.split(";")]
        crops = [square_crop(frame, b["uv"]) for b in found]
    else:
        empty = config.reference_photo(profile, info, args.empty)
        if not empty.is_file():
            ap.error(f"缺少空台面照片 {empty}，请用 --empty 指定照片。")
        found = blocks.find_blocks(frame, camera.imread_unicode(empty), model, info)
        crops = [face_image(frame, b, model, info) for b in found]
    if not found:
        raise SystemExit("no blocks found: pass --centers")
    if args.probe:
        return probe(args.models, crops[0])

    out = camera.run_dir() / f"vlm_{datetime.datetime.now():%H%M%S}"
    picture = numbered(frame, found, model, info)
    camera.write_jpg(out / "numbered.jpg", picture)
    for i, c in enumerate(crops, 1):
        camera.write_jpg(out / f"crop_{i}.jpg", c)
    local_bins = {b["slot"]: color for color, b in bins.find(frame, model, info=info).items()}
    print(f"scene {args.scene}: {len(found)} blocks, local bins {local_bins} -> {out.relative_to(ROOT)}")
    if args.dry:
        return
    content = [{"type": "image_url", "image_url": {"url": jpeg_url(picture, 1600)}}]
    if not args.no_crops:
        for i, c in enumerate(crops, 1):
            content += [{"type": "text", "text": f"方块 {i} 顶面放大："}, {"type": "image_url", "image_url": {"url": jpeg_url(c)}}]
    prompt = PROMPT_LABELS if args.task == "labels" else PROMPT_INSTRUCTIONS.format(
        instructions="\n".join(f"- {t}" for t in INSTRUCTIONS))
    content.append({"type": "text", "text": prompt})

    lock = threading.Lock()

    def run(spec):
        for n in range(args.repeat):
            record = {"model": spec, "run": n + 1, "scene": str(args.scene), "task": args.task,
                      "crops": not args.no_crops, "thinking": not args.no_thinking}
            try:
                text, secs, usage = ask(spec, content, thinking=not args.no_thinking)
                answer, clean = parse_json(text)
                record.update(seconds=secs, usage=usage, clean_json=clean, answer=answer, raw=text)
            except Exception as exc:  # one failing model must not end the comparison
                record.update(error=f"{type(exc).__name__}: {str(exc)[:300]}")
            with lock:
                with (out / "answers.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                show(record)

    with ThreadPoolExecutor(max_workers=len(args.models)) as pool:
        list(pool.map(run, args.models))
    print(f"log -> {out.relative_to(ROOT)}")


def show(r):
    print(f"\n== {r['model']} #{r['run']} ({'thinking' if r['thinking'] else 'no thinking'})")
    if "error" in r:
        print("  ERROR", r["error"])
        return
    u = r["usage"]
    print(f"  {r['seconds']}s, {u.get('prompt_tokens')} in / {u.get('completion_tokens')} out, clean JSON: {r['clean_json']}")
    a = r["answer"]
    if not a:
        print("  (no JSON)", r["raw"][:300])
        return
    for b in a.get("blocks", []):
        print(f"  {b.get('id')}: {b.get('object')} / {b.get('object_en')} | cube {b.get('cube_color')} | "
              f"{len(b.get('tags', []))} tags | {b.get('garbage')} | alt {b.get('alternatives', b.get('confusable_with'))} | "
              f"conf {b.get('confidence')}")
    print("  bins:", {b.get("slot"): b.get("color") for b in a.get("bins", [])},
          "| unnumbered:", a.get("unnumbered_blocks"), "| hand:", a.get("hand_in_view"))
    for t in a.get("tasks", []):
        print(f"  {t.get('instruction')} -> {t.get('block_ids')} -> {t.get('bin_slot')}")


if __name__ == "__main__":
    sys.exit(main())
