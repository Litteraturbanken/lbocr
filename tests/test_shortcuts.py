"""The normal setting skips work that cannot change the result. These check that it is only such work."""

import random
import sys
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw

from lbocr.fenrir import geometry, pack
from lbocr.fenrir.text import differences, fill, merge

sys.modules.setdefault("cv2", MagicMock())  # lbocr itself does not install it; nothing below uses it
from lbocr.fenrir import reader  # noqa: E402


class PackTests(unittest.TestCase):
    def test_every_token_sees_its_own_string_and_nothing_else(self):
        rng = random.Random(3)
        strings = []
        for _ in range(60):
            start = [rng.randint(1, 50) for _ in range(rng.randint(2, 40))]
            strings += [start + [rng.randint(1, 50) for _ in range(rng.randint(1, 12))] for _ in range(rng.randint(1, 5))]
        strings.append(list(strings[-1]))
        found = {i: {} for i in range(len(strings))}
        used = 0
        for tokens, positions, mask, asked in pack.rows(strings, 200):
            used += len(tokens)
            for i, place, token in asked:
                seen = [k for k in range(len(tokens)) if mask[place][k]]
                before = [t for _, t in sorted((positions[k], tokens[k]) for k in seen)]
                self.assertEqual(sorted(positions[k] for k in seen), list(range(len(seen))))
                self.assertEqual(before, strings[i][: len(before)])
                self.assertEqual(token, strings[i][len(before)])
                found[i][len(before)] = token
        for i, ids in enumerate(strings):
            self.assertEqual(found[i], dict(enumerate(ids[1:], 1)))
        self.assertLess(used, 0.8 * sum(map(len, strings)))


class ThirdReadingTests(unittest.TestCase):
    text = "\n".join(f"rad nummer {n} med litet text på sidan" for n in range(20))

    def page(self):
        im = Image.new("RGB", (800, 1200), "white")
        draw = ImageDraw.Draw(im)
        for n in range(20):
            draw.rectangle((100, 100 + 50 * n, 700, 120 + 50 * n), fill="black")
        return im

    def test_places_where_readings_differ(self):
        self.assertEqual(differences(self.text, self.text.replace("\n", " ")), [])
        found = differences(self.text, self.text.replace("nummer 10", "nummor 10"))
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0], 0.5, delta=0.03)
        self.assertEqual(len(differences(self.text, self.text + "\nIambic.")), 8)
        self.assertEqual(len(differences(self.text + "\nIambic.", self.text)), 8)

    def test_what_was_not_read_again_stays(self):
        lines = self.text.split("\n")
        part = "\n".join(lines[8:12]).replace("10", "1O")
        self.assertEqual(fill(self.text, part), self.text.replace("10", "1O"))
        self.assertEqual(fill(self.text, ""), self.text)

    def test_bands_cover_the_places(self):
        paper = self.page()
        self.assertEqual(list(geometry.bands(paper, [], 0.04)), [])
        one = list(geometry.bands(paper, [0.5], 0.04))
        self.assertEqual(len(one), 1)
        self.assertLess(one[0].height / one[0].width, 0.3)
        everything = list(geometry.bands(paper, [n / 50 for n in range(51)], 0.04))
        self.assertEqual(len(everything), 4)

    def test_third_reading_only_where_the_others_differ(self):
        model = MagicMock()
        self.assertEqual(reader._close(model, self.page(), self.text, self.text), self.text)
        model.read.assert_not_called()
        halves = self.text.replace("nummer 10", "nummor 10")
        model.read.return_value = "\n".join(self.text.split("\n")[9:12]), True
        close = reader._close(model, self.page(), self.text, halves)
        self.assertEqual(model.read.call_count, 1)
        self.assertEqual(merge([halves, self.text, close]), self.text)

    def test_the_whole_page_when_a_piece_is_missing(self):
        model = MagicMock()
        model.read.side_effect = [("\n".join(self.text.split("\n")[n : n + 5]), True) for n in range(0, 20, 5)]
        self.assertEqual(reader._close(model, self.page(), self.text + "\nIambic.", self.text), self.text)
        self.assertEqual(model.read.call_count, 4)

    def test_a_failed_band_leads_to_the_full_page(self):
        model = MagicMock()
        model.read.return_value = "x", False
        with patch.object(reader, "_bands", return_value=("allt", True)) as bands:
            self.assertEqual(reader._close(model, self.page(), self.text, self.text.replace("nummer 10", "nummor 10")), "allt")
        bands.assert_called_once()


if __name__ == "__main__":
    unittest.main()
