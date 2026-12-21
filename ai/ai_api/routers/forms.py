from __future__ import annotations

from fastapi import APIRouter, Depends

from ai_service.checker import rule_proposals
from ai_service.checker.rule_engine import validate_rules
from ai_service.validation.form_rules import validate_conditional_config
from ai_api.adapters import proctth
from ai_api.context import AppContext
from ai_api.deps import get_ctx, heavy, light
from ai_api.errors import ApiError
from ai_api.schemas import ConvertProctthRequest, ProposeRulesRequest, ProposeRulesResponse, ValidateFormRequest, ValidateFormResponse
from ai_api.security import Principal

router = APIRouter(prefix="/v1", tags=["Forms"])


@router.post("/forms/validate", response_model=ValidateFormResponse, dependencies=[Depends(light)],
             summary="Validate a form's AI configuration before saving it",
             description="Reports consistency rules and conditional-mandatory settings that point at unknown fields or use unsupported operators.")
def validate_form(body: ValidateFormRequest):
    questions = [q for s in body.form.sections for q in s.questions]
    errors = validate_rules(questions, body.form.consistency_rules) + validate_conditional_config(questions)
    return ValidateFormResponse(valid=not errors, errors=errors)


@router.post("/forms/rules/propose", response_model=ProposeRulesResponse, summary="Propose cross-field rules from the linked protocol (needs review)",
             description="The model PROPOSES rules; none is active until a person approves it and you store it in the form's `consistencyRules`.")
async def propose(body: ProposeRulesRequest, _: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    rules, notes = await rule_proposals.propose_rules(body.form, ctx.retrieve)
    return ProposeRulesResponse(rules=rules, notes=notes)


@router.post("/convert/proctth", summary="Convert a ProCTTH form export (and saved values) to the AI service format",
             description="Returns the form definition, the answers (if `formValues` were sent), a field map and warnings for anything that could not be converted.",
             dependencies=[Depends(light)])
def convert(body: ConvertProctthRequest) -> proctth.ConversionResult:
    try:
        return proctth.convert(body.proctth_form, body.form_values, body.options)
    except ValueError as e:
        raise ApiError(422, "invalid_proctth_form", str(e)) from e
