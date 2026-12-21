"""
OCR text extraction for source-document reconciliation, powered by
PaddleOCR PP-OCRv6: PP-OCRv6_small_det (text detection, ~7.7M params) +
PP-OCRv6_medium_rec (text recognition). Both are small CPU-friendly models.

First run: the two models download by themselves (PaddleX tries Hugging Face,
AIStudio, ModelScope and BOS in turn and caches them under ~/.paddlex, or
under PADDLE_PDX_CACHE_HOME). Set OCR_PRELOAD=true (default) to fetch/load them
when the server starts, so the first upload never waits for the download and a
network problem shows up in the log immediately. For offline machines, download
the model folders once and point OCR_DET_MODEL_DIR / OCR_REC_MODEL_DIR at them.

PaddleOCR reads images AND PDFs directly (no Poppler/Tesseract needed). A PDF
that already has a native text layer still skips OCR.

Layout: the engine returns separate text lines with boxes. They are regrouped
into rows (left-to-right inside a row, top-to-bottom overall) so a label and its
value stay on one line ("Pulse   72 bpm"), which is what the field extraction expects.

Reliability: the real mean recognition confidence of the lines (0-100). When the
engine reports no scores, OCR_DEFAULT_RELIABILITY is used instead.
"""
import os
import threading
from dataclasses import dataclass, field

from ai_service.config import settings
from ai_service.observability import traceable

IMAGE_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/tiff"}

# A PDF's native text layer is exact (no recognition step), so it keeps a
# fixed near-ceiling score.
NATIVE_PDF_TEXT_RELIABILITY = 97

_pipeline = None
_pipeline_lock = threading.Lock()


def _get_pipeline():
    """Lazily build the PP-OCRv6 pipeline once (the first call downloads the models)."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline
        # Skip PaddleX's slow "which model host is reachable?" probe; it simply
        # tries every host in turn when downloading.
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        try:
            from paddleocr import PaddleOCR
        except ImportError as e:
            raise RuntimeError(
                "PaddleOCR is not installed. Run: "
                "pip install paddlepaddle==3.2.1 \"paddleocr>=3.7.0,<3.8\""
            ) from e

        kwargs: dict = {
            "text_detection_model_name": settings.ocr_det_model,
            "text_recognition_model_name": settings.ocr_rec_model,
            # Only detection + recognition: no extra models to download, and faster.
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if settings.ocr_det_model_dir:
            kwargs["text_detection_model_dir"] = settings.ocr_det_model_dir
        if settings.ocr_rec_model_dir:
            kwargs["text_recognition_model_dir"] = settings.ocr_rec_model_dir
        if settings.ocr_device:
            kwargs["device"] = settings.ocr_device
        try:
            _pipeline = PaddleOCR(**kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Could not start PaddleOCR ({settings.ocr_det_model} + {settings.ocr_rec_model}): {e}. "
                "On first run the models are downloaded, so the server needs internet access to "
                "Hugging Face / ModelScope / Baidu BOS; offline, set OCR_DET_MODEL_DIR and OCR_REC_MODEL_DIR."
            ) from e
        return _pipeline


def preload_ocr() -> None:
    """Load (and, on first run, download) the OCR models ahead of the first upload.
    Never raises: failures are logged and retried at the first real OCR."""
    import logging

    try:
        _get_pipeline()
        logging.getLogger("app").info("OCR models ready (%s + %s)", settings.ocr_det_model, settings.ocr_rec_model)
    except Exception as e:
        logging.getLogger("app").warning("OCR preload failed (will retry on first use): %s", e)


def _get(res, key):
    try:
        return res[key]
    except Exception:
        data = getattr(res, "json", None)
        if isinstance(data, dict):
            return data.get("res", data).get(key)
    return None


def _items(res) -> list[tuple]:
    """(x0, y0, x1, y1, text, score) for each recognised line of one page result."""
    texts = _get(res, "rec_texts")
    if texts is None:
        return []
    scores = _get(res, "rec_scores")
    scores = [] if scores is None else list(scores)
    boxes = _get(res, "rec_boxes")
    polys = _get(res, "rec_polys")
    out = []
    for i, t in enumerate(list(texts)):
        t = str(t).strip()
        if not t:
            continue
        if boxes is not None and len(boxes) > i:
            x0, y0, x1, y1 = [float(v) for v in list(boxes[i])[:4]]
        elif polys is not None and len(polys) > i:
            xs = [float(p[0]) for p in polys[i]]
            ys = [float(p[1]) for p in polys[i]]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        else:
            x0, y0, x1, y1 = 0.0, float(i) * 10, 1.0, float(i) * 10 + 8
        out.append((x0, y0, x1, y1, t, float(scores[i]) if i < len(scores) else None))
    return out


def _page_text(items: list[tuple]) -> str:
    """Regroup detected lines into reading-order rows: top to bottom, left to right."""
    if not items:
        return ""
    heights = sorted(max(1.0, it[3] - it[1]) for it in items)
    med_h = heights[len(heights) // 2]
    items = sorted(items, key=lambda it: ((it[1] + it[3]) / 2, it[0]))
    rows: list[list[tuple]] = []
    for it in items:
        cy = (it[1] + it[3]) / 2
        if rows:
            row_cy = sum((r[1] + r[3]) / 2 for r in rows[-1]) / len(rows[-1])
            if abs(cy - row_cy) <= 0.6 * med_h:
                rows[-1].append(it)
                continue
        rows.append([it])
    lines = []
    for row in rows:
        row.sort(key=lambda it: it[0])
        line = row[0][4]
        for prev, cur in zip(row, row[1:]):
            line += ("   " if cur[0] - prev[2] > 1.5 * med_h else " ") + cur[4]
        lines.append(line)
    return "\n".join(lines)


def _run_paddle_detailed(file_path: str) -> tuple[str, float, list[float]]:
    """-> (text, mean confidence 0-100, every line's confidence 0-1)."""
    pipeline = _get_pipeline()
    try:
        results = list(pipeline.predict(file_path))
    except Exception as e:
        raise RuntimeError(f"PaddleOCR failed to read the document: {e}") from e

    pages, scores = [], []
    for res in results:
        items = _items(res)
        t = _page_text(items)
        if t:
            pages.append(t)
        scores += [it[5] for it in items if it[5] is not None]
    text = "\n\n".join(pages)
    if scores:
        reliability = 100.0 * sum(scores) / len(scores)
    else:
        reliability = float(settings.ocr_default_reliability) if text.strip() else 0.0
    return text, reliability, scores


def _run_paddle(file_path: str) -> tuple[str, float]:
    text, reliability, _scores = _run_paddle_detailed(file_path)
    return text, reliability


def ocr_image(file_path: str) -> tuple[str, float]:
    return _run_paddle(file_path)


def ocr_pdf(file_path: str) -> tuple[str, float]:
    """OCR a scanned/image-based PDF (PaddleOCR renders and reads the PDF pages itself)."""
    return _run_paddle(file_path)


HANDWRITING_WARNING = (
    "This document looks handwritten or low quality. Machine reading of handwriting is unreliable, "
    "so the AI result is NOT relied on: a difference is shown as UNCLEAR and no query is raised "
    "automatically. Check the paper source."
)


@dataclass
class OcrOutcome:
    text: str
    reliability: int
    method: str  # native_pdf_text | ocr_image | ocr_scanned_pdf | vision_llm
    handwriting_suspected: bool = False
    warnings: list[str] = field(default_factory=list)
    mean_confidence: float | None = None  # raw engine mean, 0-100
    low_conf_share: float | None = None   # share of lines below ocr_low_conf_line


def assess_quality(scores: list[float], text: str, fallback_reliability: float) -> tuple[int, bool, list[str], float | None, float | None]:
    """Judge how much an OCR result can be trusted. PURE function (unit-tested).

    A plain mean hides a bad scan: a page whose printed header reads at 99% and whose
    handwriting reads at 40% still averages ~80%. So we also look at the share of
    low-confidence lines, lower the reported reliability accordingly and flag the
    document as probably handwritten when either signal is bad."""
    warnings: list[str] = []
    if not scores:
        rel = int(round(fallback_reliability))
        if not text.strip():
            warnings.append("No text could be read from this document.")
        return rel, False, warnings, None, None
    mean = sum(scores) / len(scores)
    low = sum(1 for sc in scores if sc < settings.ocr_low_conf_line) / len(scores)
    reliability = int(round(100 * mean * (1 - 0.5 * low)))
    suspected = mean < settings.ocr_handwriting_mean or low >= settings.ocr_low_conf_share
    if suspected:
        warnings.append(HANDWRITING_WARNING)
    if len(text.strip()) < 20:
        warnings.append("Almost no text was read from this document; it may be blank, rotated or too blurry.")
    return reliability, suspected, warnings, round(100 * mean, 1), round(low, 2)


def _enhanced_copy(file_path: str) -> str | None:
    """Re-scan helper: write an enlarged, grey, contrast-stretched copy of an image to a temp
    file and return its path (None if it cannot be done). A small or faint photo often makes
    the detector miss most lines; enlarging it to ~2000 px on the long side recovers them."""
    try:
        import tempfile

        from PIL import Image, ImageOps

        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img).convert("L")
            longest = max(img.size)
            if longest < 2000:
                scale = 2000 / longest
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
            img = ImageOps.autocontrast(img, cutoff=1)
            fd, tmp = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            img.save(tmp, format="PNG")
            return tmp
    except Exception:
        return None


@traceable(run_type="tool", name="ocr.extract_document")
def extract_document(file_path: str, mime_type: str, enhance: bool = False) -> OcrOutcome:
    """OCR / text-layer extraction plus a quality verdict. Blocking: run it in a thread.
    `enhance` (the CRA's "Re-scan") reads an enlarged, contrast-stretched copy of an image."""
    if mime_type in IMAGE_MIME_TYPES or mime_type == "application/pdf":
        if mime_type == "application/pdf":
            from ai_service.rag.extract_text import extract_text

            pages = extract_text(file_path, mime_type)
            text_layer = "\n\n".join(p["text"] for p in pages).strip()
            if text_layer:  # exact digital text: nothing was "recognised", so nothing can be misread
                return OcrOutcome(text_layer, NATIVE_PDF_TEXT_RELIABILITY, "native_pdf_text")
            method = "ocr_scanned_pdf"
        else:
            method = "ocr_image"
        tmp = _enhanced_copy(file_path) if (enhance and mime_type in IMAGE_MIME_TYPES) else None
        try:
            text, mean_conf, scores = _run_paddle_detailed(tmp or file_path)
        finally:
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        rel, suspected, warnings, mean_raw, low = assess_quality(scores, text, mean_conf)
        return OcrOutcome(text, rel, method, suspected, warnings, mean_raw, low)

    raise ValueError(f"Unsupported source document type for OCR: {mime_type}")


def extract_ocr_text(file_path: str, mime_type: str) -> tuple[str, int, str]:
    """Backwards-compatible entrypoint. Returns (text, reliability_percent, method) —
    method is one of "native_pdf_text", "ocr_image", "ocr_scanned_pdf"."""
    o = extract_document(file_path, mime_type)
    return o.text, o.reliability, o.method
