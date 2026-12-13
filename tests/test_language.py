"""Instructions -> tasks, and the choice among recognised blocks."""

import unittest

from team.language import Refused, parse
from team.recognize import choose


class ParseTest(unittest.TestCase):
    def check(self, text, target="", color="", relation=(), all=False, destination=""):
        t = parse(text)
        self.assertEqual((t.target, t.color, t.relation, t.all, t.destination),
                         (target, color, list(relation), all, destination), text)

    def test_chinese(self):
        self.check("把闹钟放进绿桶", "clock", destination="bin:green")
        self.check("把左边的动物扔到 Bin C", "animal", relation=["left"], destination="slot:C")
        self.check("把红色方块放到D桶", color="red", destination="slot:D")
        self.check("把右上角的方块放到红桶", relation=["right", "upper"], destination="bin:red")
        self.check("把所有动物放进灰桶", "animal", all=True, destination="bin:gray")
        self.check("把粉色的花放进红色垃圾桶", "pink flower", destination="bin:red")
        self.check("把最左边的方块放到中间", relation=["left"], destination="center")
        self.check("把机器人放进绿桶", "robot", destination="bin:green")

    def test_english(self):
        self.check("Put the lower red block to the center!", color="red", relation=["lower"], destination="center")
        self.check("put the white cat in bin D", "white cat", destination="slot:D")
        self.check("put the sneaker into the gray trash can", "sneaker", destination="bin:gray")
        self.check("Pass me the flower", "flower")  # not "lower"
        self.check("all green blocks", color="green", all=True)
        self.check("all the containers", "container", all=True)

    def test_people_are_refused(self):
        for text in ("把人放进红桶", "put the person into bin A", "把小孩扔进绿桶"):
            with self.assertRaises(Refused):
                parse(text)

    def test_unclear(self):
        for text in ("", "把狗放到桌子上", "把麒麟放进绿桶"):
            with self.assertRaises(ValueError):
                parse(text)


class ChooseTest(unittest.TestCase):
    FOUND = [{"uv": [900, 600]}, {"uv": [1100, 600]}, {"uv": [900, 760]}, {"uv": [1100, 760]}]
    COLORS = [("red", 1), ("yellow", 1), ("red", 1), ("yellow", 1)]

    def pick(self, text, scores):
        return choose(parse(text), self.FOUND, scores, self.COLORS)

    def test_best_match(self):
        self.assertEqual(self.pick("把狗放进绿桶", [0.0, 0.9, 0.1, 0.0]), [1])
        self.assertEqual(self.pick("把狗放进绿桶", [0.0, 0.1, 0.1, 0.0]), [])

    def test_relations_and_colors(self):
        self.assertEqual(self.pick("put the lower red block to the center", [1] * 4), [2])
        self.assertEqual(self.pick("把右上角的方块放到红桶", [1] * 4), [1])
        self.assertEqual(self.pick("把左边的狗放到红桶", [0, 0.9, 0.7, 0]), [2])

    def test_all(self):
        self.assertEqual(self.pick("把所有动物放进灰桶", [0.9, 0, 0, 0.95]), [3, 0])


if __name__ == "__main__":
    unittest.main()
