import random
import unittest

from lbocr.fenrir.draft import follow, guess

END = 0


class Model:
    """Reads out `page`. At the `close` places it errs, unless it is given that token alone."""

    def __init__(self, page, close=()):
        self.page, self.close = [*page, END], set(close)
        self.known, self.steps = [], 0

    def step(self, tokens):
        self.steps += 1
        best, lead = [], []
        for token in tokens:
            self.known.append(token)
            n = len(self.known)
            right = self.known == self.page[:n] and n < len(self.page)
            best.append(self.page[n] if right else 99)
            lead.append(5.0)
            if n in self.close:
                lead[-1] = 0.1
                if len(tokens) > 1:
                    best[-1] = 98
        return best, lead

    def trim(self, n):
        del self.known[len(self.known) - n :]

    def read(self, draft, limit=1000):
        return follow(self.step, self.trim, self.page[0], draft, lambda t: t == END, limit)


class DraftTests(unittest.TestCase):
    def test_the_draft_never_changes_the_text(self):
        rng = random.Random(1)
        for _ in range(300):
            page = [rng.randint(1, 30) for _ in range(rng.randint(1, 120))]
            draft = [rng.randint(1, 30) if rng.random() < 0.15 else t for t in page if rng.random() > 0.05]
            model = Model(page, rng.sample(range(1, 121), 8))
            self.assertEqual(model.read(draft), (page, True))
            self.assertEqual(model.known, page)

    def test_a_good_draft_saves_steps_and_a_useless_one_costs_none(self):
        page = [random.Random(2).randint(1, 200) for _ in range(120)]
        good, useless, none = Model(page), Model(page), Model(page)
        good.read(page)
        useless.read([500] * 100)
        none.read([])
        self.assertLess(good.steps, 15)
        self.assertEqual(useless.steps, none.steps)

    def test_stops_at_the_limit(self):
        page = list(range(1, 60))
        self.assertEqual(Model(page).read(page, limit=30), (page[:30], False))

    def test_nearest_of_equal_places(self):
        draft = [1, 2, 3, 9, 9, 1, 2, 3, 7]
        self.assertEqual(guess([1, 2, 3], draft, at=0), 3)
        self.assertEqual(guess([1, 2, 3], draft, at=8), 8)
        self.assertIsNone(guess([4], draft, at=0))


if __name__ == "__main__":
    unittest.main()
