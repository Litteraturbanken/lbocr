import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("train", Path(__file__).parents[1] / "training/train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


class Letters:
    """A tokenizer with one token per two characters."""
    eos_token_id, all_special_ids = 0, [0]

    def __call__(self, text, **_):
        self.text, spans = text, [(i, min(i + 2, len(text))) for i in range(0, len(text), 2)]
        return {"input_ids": list(range(1, len(spans) + 1)), "offset_mapping": spans}

    def decode(self, ids, **_):
        return self.text


class Training(unittest.TestCase):
    def test_order_depends_on_the_pages_only(self):
        pages = [{"id": f"p{i}", "script": "roman" if i % 5 == 0 else "fraktur"} for i in range(20)]
        steps = train.order(pages)
        self.assertEqual(steps, train.order(pages[::-1]))
        self.assertEqual(len(steps), train.EPOCHS * (16 + 4 * train.ROMAN))
        self.assertEqual([p["id"] for p in steps].count("p5"), train.EPOCHS * train.ROMAN)

    def test_learning_rate_rises_and_falls(self):
        rates = [train.rate(i, 1000) for i in range(1, 1001)]
        self.assertEqual(max(rates), rates[train.WARMUP - 1])
        self.assertAlmostEqual(rates[-1], train.FLOOR, places=4)

    def test_only_whole_tokens_on_checked_lines_count(self):
        lines = [{"text": "abc", "checked": True}, {"text": "defg", "checked": False}, {"text": "hi", "checked": True}]
        ids, keep = train.targets(Letters(), lines)  # ab|c\n|de|fg|\nh|i and the end of the page
        self.assertEqual(keep, [1, 0, 0, 0, 0, 1, 1])
        self.assertEqual(ids[-1], 0)


if __name__ == "__main__":
    unittest.main()
