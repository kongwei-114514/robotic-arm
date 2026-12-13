"""Turn an instruction in Chinese or English into a Task. Rules and word lists only: offline, instant, testable.

  "把闹钟放进绿桶"                          -> clock -> green bin
  "Put the lower red block to the center!"  -> red block, lowest in the picture -> center of the board
  "把左边的动物扔到 Bin C"                   -> leftmost of the animals -> slot C

Colour words go with what they describe: "red block" is the colour of the cube,
"white cat" stays in the phrase that is matched against the picture.
"""
import re
from dataclasses import dataclass, field

COLORS = {"red": "红", "green": "绿", "blue": "蓝", "yellow": "黄", "gray": "灰", "white": "白", "black": "黑",
          "orange": "橙", "brown": "棕", "pink": "粉", "purple": "紫"}
COLOR_ALIASES = {"grey": "gray", "橘": "orange", "褐": "brown"}
BIN_COLORS = ("red", "green", "blue", "gray")

NOUNS = {  # Chinese word -> what CLIP is asked for; longer words win
    "苹果": "apple", "香蕉": "banana", "橙子": "orange fruit", "橘子": "orange fruit", "葡萄": "grapes", "西瓜": "watermelon",
    "草莓": "strawberry", "梨": "pear", "桃子": "peach", "柠檬": "lemon", "西红柿": "tomato", "番茄": "tomato",
    "胡萝卜": "carrot", "白菜": "cabbage", "汉堡": "hamburger", "汉堡包": "hamburger", "披萨": "pizza", "薯条": "french fries",
    "面包": "bread", "蛋糕": "cake", "松饼": "pancake", "鸡蛋": "egg", "甜甜圈": "donut", "冰淇淋": "ice cream", "咖啡": "cup of coffee",
    "猫": "cat", "狗": "dog", "小狗": "dog", "小猫": "cat", "柯基": "corgi dog", "哈士奇": "husky dog", "兔子": "rabbit",
    "马": "horse", "牛": "cow", "羊": "sheep", "猪": "pig", "熊": "bear", "熊猫": "panda", "老虎": "tiger", "狮子": "lion",
    "大象": "elephant", "猴子": "monkey", "长颈鹿": "giraffe", "斑马": "zebra", "鸟": "bird", "鸭子": "duck", "鸡": "chicken",
    "鱼": "fish", "乌龟": "turtle", "蝴蝶": "butterfly", "玫瑰": "pink rose flower", "玫瑰花": "pink rose flower", "花": "flower",
    "向日葵": "sunflower", "树": "tree", "植物": "plant", "钟": "clock", "闹钟": "clock", "时钟": "clock", "钟表": "clock",
    "手表": "wrist watch", "鞋": "shoe", "鞋子": "shoe", "运动鞋": "sneaker", "球鞋": "sneaker", "帽子": "hat", "衣服": "clothes",
    "包": "bag", "背包": "backpack", "书包": "backpack", "雨伞": "umbrella", "眼镜": "glasses", "枪": "handgun", "手枪": "handgun",
    "刀": "knife", "剪刀": "scissors", "锤子": "hammer", "书": "book", "笔": "pen", "铅笔": "pencil", "手机": "mobile phone",
    "电脑": "computer", "笔记本电脑": "laptop computer", "键盘": "keyboard", "鼠标": "computer mouse", "电视": "television",
    "相机": "camera", "耳机": "headphones", "电池": "battery", "灯泡": "light bulb", "杯子": "cup", "瓶子": "bottle",
    "玻璃瓶": "glass bottle", "水瓶": "water bottle", "易拉罐": "soda can", "碗": "bowl", "垃圾桶图案": "trash can",
    "篮球": "basketball", "足球": "soccer ball", "排球": "volleyball", "网球": "tennis ball", "球": "ball", "吉他": "guitar",
    "钢琴": "piano", "玩具": "toy", "旧玩具": "old toy", "机器人": "robot", "汽车": "car", "车": "car", "公交车": "bus", "卡车": "truck",
    "火车": "train", "飞机": "airplane", "船": "boat", "自行车": "bicycle", "摩托车": "motorcycle", "椅子": "chair",
    "桌子": "table", "沙发": "sofa", "床": "bed", "钥匙": "key", "药": "medicine pills", "房子": "house",
}
GROUPS = {  # a class of things -> its usual members; the best member counts
    "animal": ["cat", "dog", "bird", "horse", "rabbit", "fish", "bear", "elephant", "cow", "panda"],
    "pet": ["cat", "dog", "rabbit"],
    "food": ["hamburger", "apple", "banana", "bread", "cake", "pizza", "tomato"],
    "fruit": ["apple", "banana", "orange fruit", "grapes", "strawberry", "watermelon"],
    "plant": ["flower", "tree", "potted plant"],
    "container": ["soda can", "glass bottle", "cup", "trash can", "box", "bowl"],
    "vehicle": ["car", "bus", "truck", "bicycle", "airplane", "train", "boat"],
    "weapon": ["handgun", "knife", "rifle"],
    "timepiece": ["clock", "wrist watch"],
    "footwear": ["shoe", "sneaker", "boot"],
    "ball": ["basketball", "soccer ball", "tennis ball", "volleyball"],
}
GROUPS_ZH = {"动物": "animal", "宠物": "pet", "食物": "food", "吃的": "food", "水果": "fruit", "植物": "plant", "容器": "container",
             "交通工具": "vehicle", "车辆": "vehicle", "武器": "weapon", "危险物品": "weapon", "看时间的": "timepiece",
             "计时工具": "timepiece", "穿在脚上的": "footwear"}
RELATIONS = {  # in the picture
    "left": r"左上角?|左下角?|最?左[边侧面]?|\b(leftmost|left)\b",
    "right": r"右上角?|右下角?|最?右[边侧面]?|\b(rightmost|right)\b",
    "upper": r"左上角?|右上角?|最?上[边面方]|最上|\b(topmost|uppermost|upper|top)\b",
    "lower": r"左下角?|右下角?|最?下[边面方]|最下|\b(lowest|lower|bottom)\b",
    "middle": r"中间的|中央的|\b(middle|central)\b",
}
PEOPLE = r"人类|人物|真人|男人|女人|小孩|孩子|婴儿|老人|同学|老师|(?<!器)人(?![形工])|\b(human|person|people|man|woman|boy|girl|child|kid|baby|hand|face)s?\b"
BLOCK = r"方块|积木|木块|方形|\b(blocks?|cubes?)\b"
VERBS_EN = r"\b(please|can you|could you|put|place|move|pick up|pick|take|throw|drop|sort|pass|give|show|bring|get|me|the|a|an|and|it|that|which|is|of|with|one|picture|image|photo|on)\b"


class Refused(Exception):
    """The instruction must not be carried out."""


@dataclass
class Task:
    text: str
    target: str = ""  # English phrase for the picture matcher; "" = any block
    members: list = field(default_factory=list)  # for a class word: things that belong to it
    color: str = ""  # colour of the cube itself
    relation: list = field(default_factory=list)  # left/right/upper/lower/middle, applied in order
    all: bool = False
    destination: str = ""  # bin:<color> | slot:<A-D|loading> | center | "" (not said)


def _color(text):
    for zh_or_alias, name in COLOR_ALIASES.items():
        text = text.replace(zh_or_alias, name)
    for name, zh in COLORS.items():
        if zh in text or re.search(rf"\b{name}\b", text):
            return name
    return ""


def _split(text):
    """(what, where): the part that names the block and the part that names the destination."""
    zh = re.search(r"(放进|放到|放入|放在|扔进|扔到|扔入|丢进|丢到|丢入|投进|投到|投入|移到|移动到|送到|送进|装进|分到|拿到|搬到|到|进)", text)
    if zh:
        return text[:zh.start()], text[zh.end():]
    en = re.search(r"\b(into|onto|to|in|inside)\b(?!.*\b(into|onto|to|in|inside)\b)", text)
    if en and re.search(r"\b(bin|bins|trash|can|center|centre|middle|area|box|slot|[a-d])\b", text[en.end():]):
        return text[:en.start()], text[en.end():]
    return text, ""


def _destination(where):
    slot = re.search(r"\b(?:bin|slot|box)\s*([a-d])\b|([a-d])\s*(?:号)?(?:桶|区|垃圾桶)|(?:桶|区)\s*([a-d])(?![a-z])|^\s*([a-d])\s*$", where)
    if slot:
        return "slot:" + next(g for g in slot.groups() if g).upper()
    if re.search(r"loading|装载", where):
        return "slot:loading"
    color = _color(where)
    if color in BIN_COLORS and re.search(r"桶|箱|\b(bin|bins|trash|can|box)\b|^\s*\S*色?\s*$", where):
        return "bin:" + color
    if re.search(r"中间|中心|中央|center|centre|middle", where):
        return "center"
    return ""


def parse(text):
    """Instruction -> Task. Raises Refused for people, ValueError if nothing can be understood."""
    clean = re.sub(r"[!！.。,，?？\"'“”‘’]", " ", text.strip().lower())
    if not clean.strip():
        raise ValueError("empty instruction")
    what, where = _split(clean)
    if re.search(PEOPLE, what):
        raise Refused("指令指向人，拒绝执行")
    task = Task(text=text.strip(), destination=_destination(where))
    if where.strip() and not task.destination:
        raise ValueError(f"看不懂目的地：{where.strip()}")
    task.all = bool(re.search(r"所有|全部|每个|都|\b(all|every|each)\b", what))
    what = re.sub(r"所有的?|全部的?|每个|\b(all|every|each)\b", " ", what)

    task.relation = [name for name, pattern in RELATIONS.items() if re.search(pattern, what)]
    for pattern in RELATIONS.values():
        what = re.sub(pattern, " ", what)

    color, is_block = _color(what), bool(re.search(BLOCK, what))
    for zh, group in sorted(GROUPS_ZH.items(), key=lambda kv: -len(kv[0])):
        if zh in what:
            task.target, task.members = group, GROUPS[group]
            return task
    hits = [zh for zh in NOUNS if zh in what]
    if hits:
        noun = NOUNS[max(hits, key=len)]
        task.target = f"{color} {noun}".strip() if not re.search(BLOCK, what.split(max(hits, key=len))[0]) else noun
    else:
        english = re.sub(BLOCK + "|" + VERBS_EN, " ", what)
        english = " ".join(re.findall(r"[a-z][a-z-]*", english))
        words = [w for w in english.split() if not (is_block and w == color)]
        task.target = " ".join(words)
        if is_block and color and task.target:  # "red block with a cat", "red cat block"
            task.color = color
    for word in (task.target, task.target.rstrip("s")):
        if word in GROUPS:
            task.target, task.members = word, GROUPS[word]
    if is_block and color and not hits and not task.target:
        task.color = color
    if not task.target and not task.color:
        leftover = re.sub(BLOCK + r"|[把将的个这那请帮我给拿取抓吸起来一色块在里有图案画着是 ]", "", what)
        if re.search(r"[一-鿿]", leftover):
            raise ValueError(f"不认识这个物体：{leftover}")
        if not (is_block or task.relation):
            raise ValueError(f"没有说要拿哪个方块：{text}")
    return task
