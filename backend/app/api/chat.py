from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.services.llm_service import llm_service
from app.core.logging import logger

router = APIRouter(prefix="/api/v1", tags=["Chat"])


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, description="User prompt")


class ChatResponse(BaseModel):
    reply: str


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    try:
        system_prompt = (
            "You are Brahmastra AI, a precise, helpful AI research assistant. "
            "Keep answers clear and grounded."
        )
        reply = await llm_service.generate_response(
            user_prompt=request.message,
            system_prompt=system_prompt,
        )
        return ChatResponse(reply=reply)
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate AI response.")
