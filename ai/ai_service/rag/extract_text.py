from pathlib import Path

_EMPTY_PAGE_CHARS = 20   # a page with fewer characters than this is treated as "no text layer"


def extract_text_report(file_path: str, mime_type: str) -> tuple[list[dict], dict]:
    """Returns (pages, report). pages = [{"text", "page"}]. report says what was NOT read, so a scanned or
    partly scanned document can never look complete:
      {"total_pages": int | None, "empty_pages": [int], "decode_errors": bool}"""
    path = Path(file_path)
    report: dict = {"total_pages": None, "empty_pages": [], "decode_errors": False}

    if mime_type == "application/pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        report["total_pages"] = len(reader.pages)
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if len(text) >= _EMPTY_PAGE_CHARS:
                pages.append({"text": text, "page": i + 1})
            else:
                report["empty_pages"].append(i + 1)
                if text:                       # keep the few characters that were read
                    pages.append({"text": text, "page": i + 1})
        return pages, report

    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        import mammoth

        with open(path, "rb") as f:
            result = mammoth.extract_raw_text(f)
        return [{"text": result.value, "page": None}], report

    # txt, md, csv, json: strict UTF-8; undecodable bytes are replaced AND reported (never silently dropped)
    raw_bytes = path.read_bytes()
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw = raw_bytes.decode("utf-8", errors="replace")
        report["decode_errors"] = True
    return [{"text": raw, "page": None}], report


def extract_text(file_path: str, mime_type: str) -> list[dict]:
    """Returns a list of {"text": str, "page": int | None}."""
    return extract_text_report(file_path, mime_type)[0]
