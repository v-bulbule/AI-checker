"""Plain-code reading of free text for a few safety concepts. It reports a concept
only when the text states it un-negated, and returns the exact clause so the
reviewer sees the very words used. It never infers anything that is not written."""
from __future__ import annotations

import re
from typing import Optional

LEXICON = {
    "hospitalization": [r"hospitali[sz]ed", r"hospitali[sz]ation", r"\badmitted\b", r"\badmission\b",
                        r"\binpatient\b", r"\bin-patient\b", r"\bicu\b", r"intensive care"],
    "permanent_discontinuation": [r"permanently discontinu\w*", r"discontinued permanently",
                                  r"permanent discontinuation", r"withdrawn from (?:study )?(?:treatment|drug)"],
    "temporary_interruption": [r"temporar\w+ (?:interrupt\w*|held|hold|withheld)", r"interrupted temporarily",
                               r"(?:treatment|study drug|dosing) (?:was )?(?:held|interrupted)"],
}
_NEG = re.compile(r"\b(no|not|without|denies|denied|never|none|neither|nor|n't|cannot|unable|negative for|ruled out)\b", re.I)
_CLAUSE = re.compile(r"[.;:!?\n]|,?\s+(?:but|however|although|though)\s+", re.I)


def indicates(text: str, concept: str) -> Optional[str]:
    """Return the clause in which `concept` is affirmed, else None."""
    for clause in _CLAUSE.split(text or ""):
        c = clause.strip()
        if not c:
            continue
        for pat in LEXICON[concept]:
            m = re.search(pat, c, re.I)
            if not m:
                continue
            window = " ".join(c[: m.start()].split()[-6:])
            if _NEG.search(window):
                continue
            return c
    return None
