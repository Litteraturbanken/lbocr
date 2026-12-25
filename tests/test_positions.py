"""Words from a text without coordinates end up in the right places on the page, and in the PDF."""

import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from lbocr import align, scans
from lbocr.layout import Line, load_lines, save_lines

ROWS = ["Det war en gång en konung", "ſom hade tre döttrar och", "bodde i ett ſtort ſlott", "wid hafwet med ſitt folk"]


def line(text, x, y, width=20, height=40):
    lefts = [float(x + i * width) for i in range(len(text))]
    return Line(text, lefts[0], y, lefts[-1] + width, y + height, [(x, y + 30), (lefts[-1] + width, y + 30)],
                lefts, [left + width for left in lefts])


def page(rows=ROWS, top=300):
    return [line(t, 100, top + 60 * n) for n, t in enumerate(rows)]


class AlignTests(unittest.TestCase):
    def find(self, words, text):
        return next(w for w in words if w.text == text)

    def test_words_take_the_place_of_the_letters_they_match(self):
        read = [r.replace("w", "m").replace("tre", "ire") for r in ROWS]  # Kraken's misreadings
        words = align.align("\n".join(ROWS), page(read))
        self.assertEqual([w.text for w in words], " ".join(ROWS).split())
        tre = self.find(words, "tre")
        self.assertEqual((tre.x0, tre.x1, tre.y0), (100 + 20 * 9, 100 + 20 * 12, 360))

    def test_a_line_that_stands_elsewhere_in_the_text(self):
        for extra, x, y in (("97", 900, 100), ("Rom. 7. 24.", 900, 420)):
            lines = [*page(), line(extra, x, y)]  # last for Kraken, first in the text
            words = align.align("\n".join([extra, *ROWS]), lines)
            self.assertEqual([(w.text, w.y0) for w in words[: len(extra.split())]], [(t, y) for t in extra.split()])
            self.assertEqual(words[0].x0, x)
            self.assertEqual(self.find(words, "Det").y0, 300)

    def test_two_letters_inside_a_word_are_not_a_line_of_their_own(self):
        words = align.align("\n".join(ROWS), [*page(), line("ar", 900, 100)])
        self.assertTrue(all(w.x1 <= 100 + 20 * 25 for w in words))

    def test_a_title_kraken_did_not_find_stands_between_its_neighbours(self):
        lines = [line("Till", 300, 100), *page(top=500)]
        words = align.align("\n".join(["Till", "ULRICA", "ELEONORA", *ROWS]), lines)
        first, second = self.find(words, "ULRICA"), self.find(words, "ELEONORA")
        self.assertTrue(140 <= first.y0 < first.y1 <= second.y0 < second.y1 <= 500)
        self.assertTrue(100 <= first.x0 < first.x1 <= 600)
        self.assertEqual([w.text for w in words[:4]], ["Till", "ULRICA", "ELEONORA", "Det"])

    def test_words_missing_from_a_line_do_not_cover_each_other(self):
        for read, start, text in (("XII.", 700, "Konung CARL Den XII."), ("Konung", 100, "Konung CARL Den XII.")):
            words = align.align("\n".join([text, *ROWS]), [line(read, start, 200), *page()])
            row = words[:4]
            self.assertEqual([w.text for w in row], text.split())
            self.assertEqual({w.y0 for w in row}, {200})
            self.assertTrue(all(a.x1 < b.x0 for a, b in zip(row, row[1:])), [(w.x0, w.x1) for w in row])
        gap = Line("en konung", 100, 200, 900, 240, [], *[[*range(100, 140, 20), 140, *range(780, 900, 20)],
                                                         [*range(120, 160, 20), 160, *range(800, 920, 20)]])
        words = align.align("\n".join(["en gammal konung", *ROWS]), [gap, *page()])
        self.assertTrue(140 < words[1].x0 < words[1].x1 < 780 and words[1].x1 - words[1].x0 > 300)

    def test_the_ink_shows_where_missing_words_are(self):
        im = Image.new("RGB", (1200, 1000), (230, 220, 200))
        ink = ImageDraw.Draw(im)
        boxes = [(200, 350, 340, 410), (380, 350, 560, 410), (100, 200, 260, 240), (300, 200, 420, 240)]
        for x0, y0, x1, y1 in boxes:
            for x in range(x0, x1, 20):  # letters
                ink.rectangle((x, y0, x + 13, y1 - 1), fill=(40, 30, 30))
        ink.rectangle((100, 280, 600, 283), fill=(40, 30, 30))  # a rule is no row of text
        lines = [line("XII.", 460, 200), *page(top=600)]
        words = align.align("\n".join(["Konung Carl XII.", "Efter Resan", *ROWS]), lines, im)
        for text, k in (("Efter", 0), ("Resan", 1), ("Konung", 2), ("Carl", 3)):
            w = self.find(words, text)
            for found, true in zip((w.x0, w.y0, w.x1, w.y1), boxes[k]):
                self.assertAlmostEqual(found, true, delta=8, msg=text)

    def test_no_word_leaves_the_page(self):
        words, _ = align.place("Konung af Swerige och Norge\n" + "\n".join(ROWS), [line("Norge", 60, 200), *page()],
                               Image.new("L", (640, 900), 255))
        self.assertEqual(len(words), 5 + 21)
        self.assertTrue(all(0 <= w.x0 < w.x1 <= 640 for w in words))


class ScansTests(unittest.TestCase):
    def test_pdf_with_the_words_over_the_scans(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("scans", "lines", "texts"):
                (root / name).mkdir()
            for name, lines, text in (("p1", page(), "\n".join(ROWS)), ("p2", [], "")):
                Image.new("RGB", (1200, 1500), "white").save(root / "scans" / f"{name}.jpg", dpi=(300, 300))
                save_lines(root / "lines" / f"{name}.json", lines)
                (root / "texts" / f"{name}.txt").write_text(text, encoding="utf-8")
            self.assertEqual(load_lines(root / "lines/p1.json"), page())
            found = scans.images(root / "scans")
            self.assertEqual(scans.write_pdf(found, root / "lines", root / "texts", root / "b.pdf"), 21)
            doc = pymupdf.open(root / "b.pdf")
            self.assertEqual([p.rect.width for p in doc], [288, 288])
            words = doc[0].get_text("words")
            self.assertEqual([w[4] for w in words], " ".join(ROWS).split())
            self.assertAlmostEqual(words[1][0] * 300 / 72, 180, delta=3)
            self.assertTrue(300 <= (words[1][1] + words[1][3]) / 2 * 300 / 72 <= 340)
            self.assertEqual(doc[1].get_text("words"), [])
            (root / "texts/p2.txt").unlink()
            with self.assertRaises(SystemExit):
                scans.write_pdf(found, root / "lines", root / "texts", root / "b.pdf")


if __name__ == "__main__":
    unittest.main()
