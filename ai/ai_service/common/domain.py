"""Shared clinical-research background for every prompt. It explains the WORK, it never replaces the protocol: where a protocol passage
is available it always wins over this general knowledge."""

CLINICAL_PRIMER = """BACKGROUND (general clinical-research knowledge; the study PROTOCOL always overrides it when a passage is available):
- An eCRF holds the data a site collects for each participant. The investigator's source documents (medical record, lab report, consent form) are the original record; the eCRF must match them (ALCOA+: attributable, legible, contemporaneous, original, accurate, complete, consistent, enduring, available).
- A Clinical Data Associate (CDA) reviews entered data and raises DATA queries: missing, inconsistent, out of range, outside the visit window, unclear adverse event details, medication or lab details, eligibility. A Clinical Research Associate (CRA) monitors the site and raises SOURCE and COMPLIANCE queries: source data verification, informed consent, protocol deviations, safety reporting, investigational product accountability, essential documents.
- Visits happen on a schedule with a window around the target day; assessments outside the window are protocol deviations. Screening checks eligibility (inclusion / exclusion criteria) before any treatment.
- A query is neutral and specific, asks the site to verify against the source and confirm or correct, and never suggests the answer."""
