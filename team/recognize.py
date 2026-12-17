"""Which block does the instruction mean? CLIP (zero-shot, CPU) for the picture, colour statistics for the cube.

Every top face is warped to an upright square first, so the block may lie at any
angle; the four quarter turns are all scored and the best one counts.
"""
import numpy as np

from . import blocks as blocks_mod
from . import calibration

MODEL = "ViT-B-16"
REPO, FILE, REVISION = "laion/CLIP-ViT-B-16-laion2B-s34B-b88K", "open_clip_model.safetensors", "7288da5a0d6f0b51c4a2b27c624837a9236d0112"
TEMPLATES = ("a photo of a {}.", "a picture of a {}.", "a {} printed on a card.", "a close-up photo of a {}.")
VOCABULARY = (  # what else a sticker could show: the target has to beat these
    "apple", "banana", "orange fruit", "tomato", "hamburger", "pizza", "bread", "cake", "cat", "dog", "bird", "horse", "rabbit",
    "bear", "fish", "pink rose flower", "sunflower", "tree", "clock", "wrist watch", "sneaker", "boot", "hat", "backpack",
    "handgun", "knife", "scissors", "book", "mobile phone", "laptop computer", "keyboard", "camera", "cup", "glass bottle",
    "soda can", "trash can", "basketball", "soccer ball", "guitar", "toy", "car", "airplane", "bicycle", "chair", "umbrella",
    "blank card", "person",
)
HUES = {"red": [(0, 8), (170, 180)], "orange": [(9, 19)], "yellow": [(20, 34)], "green": [(35, 88)], "blue": [(89, 130)],
        "purple": [(131, 155)], "pink": [(156, 169)]}


def face_image(frame, block, model, info, size=224):
    """The top face seen straight from above, `size` px square."""
    import cv2

    top_z = calibration.surface_z(blocks_mod.CONTACT_Z, info["led_to_tip_mm"])
    corners = blocks_mod.top_face(model, *block["xy"], block["deg"], 37.5, top_z)  # inside the worn edges
    middle = corners.mean(axis=0)
    order = np.argsort(np.arctan2(corners[:, 1] - middle[1], corners[:, 0] - middle[0]))  # clockwise in the picture
    corners = corners[order]
    corners = np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)  # start at the top left
    target = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(corners.astype(np.float32), target), (size, size),
                               flags=cv2.INTER_AREA)


def cube_color(frame, block, others, model, info, changed=None):
    """(name, share) of the cube's own colour, from the sides that are visible beside the top face; ("", 0) if none is."""
    import cv2

    top_z = calibration.surface_z(blocks_mod.CONTACT_Z, info["led_to_tip_mm"])

    def filled(poly):
        img = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillConvexPoly(img, np.rint(poly).astype(np.int32), 1)
        return img

    sides = filled(blocks_mod.cube_outline(model, *block["xy"], block["deg"], 39.0, top_z))
    sides[filled(blocks_mod.top_face(model, *block["xy"], block["deg"], 40.0, top_z)) > 0] = 0
    for o in others:  # a neighbour in front hides this side
        sides[filled(blocks_mod.top_face(model, *o["xy"], o["deg"], 40.0, top_z)) > 0] = 0
    if changed is not None:  # the fitted outline may reach a little onto the board
        sides[cv2.erode(changed, np.ones((5, 5), np.uint8)) == 0] = 0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[sides > 0].astype(int)
    if len(hsv) < 60:
        return "", 0.0
    vivid = hsv[(hsv[:, 1] > 110) & (hsv[:, 2] > 60)]
    if len(vivid) < 0.25 * len(hsv):
        return ("white" if np.median(hsv[:, 2]) > 150 else "gray"), 0.5
    shares = {name: sum(((vivid[:, 0] >= a) & (vivid[:, 0] <= b)).mean() for a, b in spans) for name, spans in HUES.items()}
    best = max(shares, key=shares.get)
    return best, round(float(shares[best]), 2)


class Recognizer:
    """Keeps the CLIP model in memory; a text is encoded once."""

    def __init__(self):
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download

        try:
            weights = hf_hub_download(REPO, FILE, revision=REVISION, local_files_only=True)
        except Exception as exc:
            raise SystemExit("CLIP weights missing (600 MB), download them once:\n"
                             f"  hf download {REPO} {FILE} --revision {REVISION}") from exc
        self.torch = torch
        self.net, _, self.prep = open_clip.create_model_and_transforms(MODEL, pretrained=weights)
        self.net.eval()
        self.tokenize = open_clip.get_tokenizer(MODEL)
        self.texts = {}

    def text(self, phrase):
        if phrase not in self.texts:
            with self.torch.no_grad():
                v = self.net.encode_text(self.tokenize([t.format(phrase) for t in TEMPLATES]))
            v = (v / v.norm(dim=-1, keepdim=True)).mean(dim=0)
            self.texts[phrase] = v / v.norm()
        return self.texts[phrase]

    def images(self, faces):
        """(N, 4, D): every face in its four quarter turns."""
        from PIL import Image

        turned = [self.prep(Image.fromarray(np.rot90(f[:, :, ::-1], k).copy())) for f in faces for k in range(4)]
        with self.torch.no_grad():
            v = self.net.encode_image(self.torch.stack(turned))
        return (v / v.norm(dim=-1, keepdim=True)).reshape(len(faces), 4, -1)

    def probabilities(self, emb, phrases):
        """(N, len(phrases)) softmax over the phrases, best quarter turn per face."""
        bank = self.torch.stack([self.text(p) for p in phrases])
        logits = (100 * emb @ bank.T).amax(dim=1)
        return logits.softmax(dim=-1).numpy()

    def name(self, emb, top=1):
        """The most likely vocabulary word(s) for every face."""
        p = self.probabilities(emb, VOCABULARY)
        order = np.argsort(-p, axis=1)[:, :top]
        return [[(VOCABULARY[j], round(float(p[i, j]), 2)) for j in row] for i, row in enumerate(order)]

    def score(self, emb, target, members=()):
        """How well each face fits `target`, 0..1, against the vocabulary."""
        wanted = [target, *members]
        same = {w for t in wanted for w in VOCABULARY if set(w.split()) & set(t.split())}  # not a rival of itself
        phrases = wanted + [w for w in VOCABULARY if w not in same]
        return self.probabilities(emb, phrases)[:, :len(wanted)].sum(axis=1)


def choose(task, found, scores, colors, min_score=0.2):
    """Indices of the blocks the task means, best first. Empty if none fits."""
    ok = list(range(len(found)))
    if task.color:
        ok = [i for i in ok if colors[i][0] == task.color]
    if task.target:
        fits = [i for i in ok if scores[i] >= min_score]
        top = max((scores[i] for i in fits), default=0)
        ok = [i for i in fits if task.all or scores[i] >= (0.5 * top if task.relation else top)]
    axes = {"left": (0, 1), "right": (0, -1), "upper": (1, 1), "lower": (1, -1)}
    for relation in task.relation:  # positions in the picture
        if len(ok) < 2:
            break
        uv = np.array([found[i]["uv"] for i in ok])
        if relation == "middle":
            key = np.linalg.norm(uv - np.array([b["uv"] for b in found]).mean(axis=0), axis=1)
        else:
            axis, sign = axes[relation]
            key = sign * uv[:, axis]
        near = 70 if len(task.relation) > 1 else 0  # "upper left": first the upper row, then the left one in it
        ok = [i for _, i in sorted(zip(key, ok)) if key[ok.index(i)] <= key.min() + near]
    return sorted(ok, key=lambda i: -scores[i]) if task.all or not task.relation else ok
