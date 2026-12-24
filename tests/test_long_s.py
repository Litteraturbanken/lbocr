import unittest

from lbocr.align import long_s
from lbocr.layout import Line


def lines(*texts):
    return [Line(t, 0, i * 20, 10 * len(t), i * 20 + 15, [], [10 * c for c in range(len(t))],
                 [10 * c + 9 for c in range(len(t))]) for i, t in enumerate(texts)]


class LongS(unittest.TestCase):
    def test_follows_the_page_inside_compounds_and_at_word_end(self):
        self.assertEqual(long_s("sin husbonde\noss så", lines("ſin husbonde", "oſſ ſå")), "ſin husbonde\noſſ ſå")

    def test_page_without_long_s_is_left_alone(self):
        self.assertEqual(long_s("sin husbonde är sysslolös", lines("sin husbonde är fyxxlolös")),
                         "sin husbonde är sysslolös")

    def test_unseen_letters_follow_the_other_letters_of_the_page(self):
        self.assertEqual(long_s("som så stora ros", lines("ſom fä xxora roe")), "ſom ſå ſtora ros")

    def test_no_lines(self):
        self.assertEqual(long_s("sista", []), "sista")


class ReaderKeepsLongS(unittest.TestCase):
    def test_restore(self):
        from lbocr.fenrir.text import restore

        self.assertEqual(restore("ſom huſbonde konft ſkrifwa", "som husbonde konst skrifwa"), "ſom huſbonde konſt ſkrifwa")
        self.assertEqual(restore("som husbonde konft", "som husbonde konst"), "som husbonde konst")

    def test_settle_without_and_with_long_s(self):
        import sys
        from unittest import mock

        # lbocr itself does not install these; nothing below uses them.
        absent = {name: mock.MagicMock() for name in ("cv2", "mlx", "mlx.core", "mlx.utils", "mlx_vlm", "mlx_vlm.generate",
                                                       "mlx_vlm.generate.ar", "mlx_vlm.models", "mlx_vlm.models.cache",
                                                       "mlx_vlm.prompt_utils", "mlx_vlm.utils")}
        with mock.patch.dict(sys.modules, absent):
            from lbocr.fenrir import reader

        seen = []

        def losses(strings):
            seen.extend(strings)
            return [0.0] * len(strings)

        text = "Then ſamme mannen ſom war en\nhuſbonde ſade thet är wiſt ſant"
        with mock.patch.object(reader.marks, "check_marks", lambda im, t, s: t), \
                mock.patch.object(reader.marks, "check_type", lambda im, t: t):
            self.assertEqual(reader.settle(None, [text] * 3, losses), text)
            self.assertFalse(any("ſ" in s for s in seen))
            plain = text.replace("ſ", "s")
            self.assertEqual(reader.settle(None, [plain] * 3, losses), plain)


if __name__ == "__main__":
    unittest.main()
