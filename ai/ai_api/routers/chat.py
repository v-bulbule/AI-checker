from __future__ import annotations

from fastapi import APIRouter, Depends

from ai_service.assistant.chatbot import chat_with_assistant
from ai_service.llm.provider import ChatMessage
from ai_api.context import AppContext
from ai_api.deps import get_ctx, heavy
from ai_api.schemas import ChatRequest, ChatResponse
from ai_api.security import Principal

router = APIRouter(prefix="/v1", tags=["Assistant"])


@router.post("/chat", response_model=ChatResponse, summary="Protocol assistant (stateless)",
             description="Send the whole conversation each time (`history`). Answers only from the listed protocol documents.")
async def chat(body: ChatRequest, _: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    reply, sources = await chat_with_assistant(body.role, body.message, [ChatMessage(role=h.role, content=h.content) for h in body.history],
                                               document_ids=body.document_ids, retrieve=ctx.retrieve)
    return ChatResponse(reply=reply, sources=sources)
