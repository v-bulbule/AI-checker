import pytest

from ai_service.config import settings
from ai_service.ocr import vision_service as v


def test_own_server_for_medgemma(monkeypatch):
    monkeypatch.setattr(settings, "ocr_vision_provider", "ollama")
    monkeypatch.setattr(settings, "ocr_vision_model", "medgemma1.5")
    monkeypatch.setattr(settings, "ocr_vision_base_url", "http://gpu:11434/")
    t = v.vision_target()
    assert t == {"provider": "ollama", "model": "medgemma1.5", "base_url": "http://gpu:11434", "own_server": True}


def test_bad_provider(monkeypatch):
    monkeypatch.setattr(settings, "ocr_vision_provider", "nope")
    with pytest.raises(ValueError):
        v.vision_target()
