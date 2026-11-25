import importlib.util
import math
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("metal_logits", Path(__file__).resolve().parents[1] / "asahi/compare_metal_logits.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(backend, logits=(0., 1., -2.)):
    return dict(source="ds4-bench", backend=backend, model="ds4flash.gguf", quality=False,
                quant_bits=0, prompt_tokens=16, frontier_tokens=16, prefill_tokens=16,
                ctx=512, vocab=3, argmax_id=1, logits=list(logits))


class MetalLogitsTest(unittest.TestCase):
    def test_equal(self):
        result = module.compare(fixture("metal"), fixture("asahi"))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["kl_metal_to_asahi"], 0)

    def test_drift_and_top1(self):
        self.assertEqual(module.compare(fixture("metal"), fixture("asahi", (0, 1.1, -2)))["status"], "FAIL")
        got = fixture("asahi", (2., 1., -2.)); got["argmax_id"] = 0
        self.assertEqual(module.compare(fixture("metal"), got, 100, 100)["status"], "FAIL")

    def test_reject_metadata(self):
        for key, value in (("backend", "cpu"), ("model", "other.gguf"), ("ctx", 1024), ("vocab", 4), ("frontier_tokens", 17), ("argmax_id", 0)):
            with self.subTest(key=key):
                got = fixture("asahi"); got[key] = value
                with self.assertRaises(ValueError): module.compare(fixture("metal"), got)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError): module.compare([], fixture("asahi"))
        for value in (math.nan, math.inf, -math.inf, 1e300, True, "0"):
            with self.assertRaises(ValueError): module.compare(fixture("metal"), fixture("asahi", (value, 1, -2)))
        for threshold in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError): module.compare(fixture("metal"), fixture("asahi"), threshold)


if __name__ == "__main__":
    unittest.main()
