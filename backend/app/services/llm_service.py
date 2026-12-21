from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from app.core.config import settings
from app.core.logging import logger


class LLMService:
    def __init__(self) -> None:
        self.llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0.3,
        )

    async def generate_response(self, user_prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=user_prompt))

        logger.info(f"Sending request to {settings.GEMINI_MODEL}")
        response = await self.llm.ainvoke(messages)
        content = response.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                b.get("text", "") if isinstance(b, dict) and b.get("type") == "text"
                else b if isinstance(b, str) else ""
                for b in content
            ]
            return "\n".join(p for p in parts if p).strip()
        return str(content)


llm_service = LLMService()
