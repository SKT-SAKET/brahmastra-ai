from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.logging import logger
from app.api.health import router as health_router
from app.api.chat import router as chat_router
from app.api.rag import router as rag_router
from app.api.agent import router as agent_router

app = FastAPI(
    title=settings.APP_NAME,
    description="Multi-Agent AI Research and Automation SaaS Platform",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(chat_router)
app.include_router(rag_router)
app.include_router(agent_router)

logger.info(f"{settings.APP_NAME} initialized in {settings.ENVIRONMENT} mode.")
