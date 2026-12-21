"""OCR service: PP-OCRv6 wiring and reading-order text assembly (no model download needed)."""
import sys
import types
import unittest
from unittest.mock import patch

from ai_service.config import settings
from ai_service.ocr import ocr_service as o


def box(x0, y0, x1, y1):
    return [x0, y0, x1, y1]


class FakeResult(dict):
    pass


class TextAssembly(unittest.TestCase):
    def test_label_and_value_stay_on_one_row_in_reading_order(self):
        res = FakeResult(
            rec_texts=["72 bpm", "Pulse", "Body weight", "62 kg", "Vital Signs"],
            rec_scores=[0.9, 0.95, 0.9, 0.8, 0.99],
            rec_boxes=[box(300, 52, 380, 70), box(20, 50, 90, 70), box(20, 90, 140, 110), box(300, 91, 360, 111), box(20, 10, 150, 30)],
        )
        text = o._page_text(o._items(res))
        self.assertEqual(text.split("\n"), ["Vital Signs", "Pulse   72 bpm", "Body weight   62 kg"])

    def test_polygons_are_used_when_boxes_are_missing(self):
        res = FakeResult(rec_texts=["A"], rec_scores=[0.5], rec_polys=[[[0, 0], [10, 0], [10, 8], [0, 8]]])
        self.assertEqual(o._items(res)[0][:4], (0.0, 0.0, 10.0, 8.0))

    def test_empty_result_gives_empty_text(self):
        self.assertEqual(o._page_text(o._items(FakeResult(rec_texts=[], rec_scores=[]))), "")


class PipelineWiring(unittest.TestCase):
    def setUp(self):
        o._pipeline = None

    def tearDown(self):
        o._pipeline = None

    def _fake_paddleocr(self, captured, results):
        class FakePaddleOCR:
            def __init__(self, **kw):
                captured.update(kw)

            def predict(self, path):
                return results

        mod = types.ModuleType("paddleocr")
        mod.PaddleOCR = FakePaddleOCR
        return patch.dict(sys.modules, {"paddleocr": mod})

    def test_uses_small_det_medium_rec_and_no_extra_models(self):
        cap = {}
        with self._fake_paddleocr(cap, []):
            o._get_pipeline()
        self.assertEqual(cap["text_detection_model_name"], "PP-OCRv6_small_det")
        self.assertEqual(cap["text_recognition_model_name"], "PP-OCRv6_medium_rec")
        for k in ("use_doc_orientation_classify", "use_doc_unwarping", "use_textline_orientation"):
            self.assertIs(cap[k], False)

    def test_reliability_is_the_mean_recognition_confidence(self):
        res = FakeResult(rec_texts=["a", "b"], rec_scores=[0.9, 0.7], rec_boxes=[box(0, 0, 5, 5), box(0, 20, 5, 25)])
        with self._fake_paddleocr({}, [res]):
            text, rel = o._run_paddle("x.png")
        self.assertEqual(text, "a\nb")
        self.assertAlmostEqual(rel, 80.0)

    def test_local_model_dirs_are_passed_for_offline_use(self):
        cap = {}
        with self._fake_paddleocr(cap, []), patch.object(settings, "ocr_det_model_dir", "/m/det"), patch.object(settings, "ocr_rec_model_dir", "/m/rec"):
            o._get_pipeline()
        self.assertEqual((cap["text_detection_model_dir"], cap["text_recognition_model_dir"]), ("/m/det", "/m/rec"))

    def test_load_failure_gives_actionable_message_and_preload_does_not_raise(self):
        class Boom:
            def __init__(self, **kw):
                raise OSError("no network")

        mod = types.ModuleType("paddleocr")
        mod.PaddleOCR = Boom
        with patch.dict(sys.modules, {"paddleocr": mod}):
            with self.assertRaises(RuntimeError) as cm:
                o._get_pipeline()
            self.assertIn("OCR_DET_MODEL_DIR", str(cm.exception))
            o.preload_ocr()  # logs, never raises


if __name__ == "__main__":
    unittest.main()
