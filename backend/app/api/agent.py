from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.agents.graph import agent_graph
from app.core.logging import logger

router = APIRouter(prefix="/api/v1/agent", tags=["Multi-Agent"])


class AgentRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    session_id: str = Field(default="default_session", min_length=1, max_length=100)


class AgentResponse(BaseModel):
    session_id: str
    route_taken: str
    final_answer: str
    sources: list[dict]


@router.post("/run", response_model=AgentResponse)
async def run_agent_workflow(request: AgentRequest) -> AgentResponse:
    try:
        initial_state = {
            "query": request.query,
            "route": "",
            "context": "",
            "draft_answer": "",
            "final_answer": "",
            "sources": [],
            "chat_history": [],
        }
        config = {"configurable": {"thread_id": request.session_id}}
        result = await agent_graph.ainvoke(initial_state, config=config)
        return AgentResponse(
            session_id=request.session_id,
            route_taken=result["route"],
            final_answer=result["final_answer"],
            sources=result["sources"],
        )
    except Exception as e:
        logger.error(f"Agent workflow failed: {e}")
        raise HTTPException(status_code=500, detail="Multi-agent workflow failed.")
