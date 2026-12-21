import asyncio
import operator
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.core.logging import logger
from app.rag.vector_store import rag_store
from app.services.llm_service import llm_service
from app.tools.web_search import web_search_tool


class AgentState(TypedDict, total=False):
    query: str
    route: str
    context: str
    draft_answer: str
    final_answer: str
    sources: list[dict]
    chat_history: Annotated[list[str], operator.add]
    retry_count: int
    verifier_status: str
    verifier_feedback: str


async def supervisor_node(state: AgentState) -> dict:
    system_prompt = (
        "You are the Supervisor Router for Brahmastra AI. "
        "Classify the user's question into exactly ONE of these three routes:\n"
        "- rag: questions about uploaded documents, PDFs, internal codes, notes, or private files.\n"
        "- web: questions asking for live/latest news, current events, or web lookups.\n"
        "- general: general knowledge, concepts, coding, architecture, or explanations.\n"
        "Respond with ONLY one lowercase word: rag, web, or general."
    )
    raw_route = await llm_service.generate_response(
        user_prompt=state["query"],
        system_prompt=system_prompt,
    )
    cleaned = raw_route.strip().lower()
    if "rag" in cleaned:
        route = "rag"
    elif "web" in cleaned:
        route = "web"
    else:
        route = "general"

    logger.info(f"[Supervisor] Routed query to: {route}")
    return {
        "route": route,
        "retry_count": 0,
        "verifier_status": "approved",
        "verifier_feedback": "",
    }


async def rag_agent_node(state: AgentState) -> dict:
    retrieved = await asyncio.to_thread(rag_store.search, state["query"], 4)
    if retrieved:
        context_text = "\n\n".join(
            f"[Source: {r.get('source', 'unknown')}, Page {r.get('page', 1)}]\n{r['content']}"
            for r in retrieved
        )
    else:
        context_text = "No matching document chunks found in ChromaDB."

    feedback = state.get("verifier_feedback", "").strip()
    feedback_block = f"\n\nVerifier Feedback to fix:\n{feedback}" if feedback else ""

    system_prompt = (
        "You are the RAG Agent for Brahmastra AI. Answer strictly using the provided document context. "
        "Cite file name and page number for every fact. If the context does not contain the answer, "
        "say so clearly without guessing."
    )
    user_prompt = (
        f"Document Context:\n{context_text}\n\n"
        f"Question: {state['query']}{feedback_block}"
    )
    draft = await llm_service.generate_response(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
    )
    logger.info(f"[RAG Agent] Draft generated using {len(retrieved)} chunks.")
    return {"context": context_text, "draft_answer": draft, "sources": retrieved}


async def web_agent_node(state: AgentState) -> dict:
    results = await asyncio.to_thread(web_search_tool.search, state["query"], 4)
    if results:
        context_text = "\n\n".join(
            f"[Web: {r.get('source', 'Web')} | {r.get('url') or 'web'}]\n{r['content']}"
            for r in results
        )
    else:
        context_text = "No web search results were returned."

    feedback = state.get("verifier_feedback", "").strip()
    feedback_block = f"\n\nVerifier Feedback to fix:\n{feedback}" if feedback else ""

    system_prompt = (
        "You are the Web Research Agent for Brahmastra AI. Synthesize an accurate, concise answer "
        "using the web search results below. Mention the source names when citing facts. "
        "If web results are empty, briefly note that live search returned no snippets and answer carefully."
    )
    user_prompt = (
        f"Web Context:\n{context_text}\n\n"
        f"Question: {state['query']}{feedback_block}"
    )
    draft = await llm_service.generate_response(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
    )
    logger.info(f"[Web Agent] Draft generated using {len(results)} web results.")
    return {"context": context_text, "draft_answer": draft, "sources": results}


async def research_agent_node(state: AgentState) -> dict:
    history_text = "\n".join(state.get("chat_history", [])[-6:])
    feedback = state.get("verifier_feedback", "").strip()
    feedback_block = f"\n\nVerifier Feedback to fix:\n{feedback}" if feedback else ""

    system_prompt = (
        "You are the Research Agent for Brahmastra AI. Use the chat history if relevant "
        "to maintain conversation continuity. Provide a clear, accurate, well-structured answer."
    )
    base_prompt = (
        f"Chat History:\n{history_text}\n\nCurrent Question: {state['query']}"
        if history_text
        else state["query"]
    )
    draft = await llm_service.generate_response(
        user_prompt=f"{base_prompt}{feedback_block}",
        system_prompt=system_prompt,
    )
    logger.info("[Research Agent] Draft generated.")
    return {"context": "General Knowledge", "draft_answer": draft, "sources": []}


async def verifier_node(state: AgentState) -> dict:
    retry_count = state.get("retry_count", 0)
    can_retry = retry_count < 1

    if can_retry:
        system_prompt = (
            "You are the Verification Agent for Brahmastra AI. Check the draft answer against the question "
            "and context for accuracy, grounding, and completeness.\n"
            "- If the draft has a clear factual error, hallucination outside the provided RAG context, "
            "or misses a core part of the question, respond starting with 'REVISE: ' followed by brief fix instructions.\n"
            "- Otherwise, return ONLY the clean, polished final answer (do NOT add prefixes like 'Approved:' or 'Final Answer:')."
        )
    else:
        system_prompt = (
            "You are the Verification Agent for Brahmastra AI. Polish the draft answer for clarity "
            "and accuracy. Return ONLY the clean final answer."
        )

    user_prompt = (
        f"Question: {state['query']}\n\n"
        f"Route: {state.get('route', 'general')}\n\n"
        f"Context:\n{state.get('context', '')}\n\n"
        f"Draft Answer:\n{state.get('draft_answer', '')}"
    )
    verdict = (await llm_service.generate_response(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
    )).strip()

    if can_retry and verdict.upper().startswith("REVISE:"):
        feedback = verdict.split(":", 1)[1].strip()
        logger.info(f"[Verifier Agent] Revision requested (retry {retry_count + 1}): {feedback}")
        return {
            "verifier_status": "revise",
            "verifier_feedback": feedback,
            "retry_count": retry_count + 1,
        }

    final = verdict if verdict else state.get("draft_answer", "")
    logger.info("[Verifier Agent] Final answer approved.")
    return {
        "verifier_status": "approved",
        "verifier_feedback": "",
        "final_answer": final,
        "chat_history": [f"User: {state['query']}", f"AI: {final}"],
    }


def route_decision(state: AgentState) -> Literal["rag_agent", "web_agent", "research_agent"]:
    route = state.get("route", "general")
    if route == "rag":
        return "rag_agent"
    if route == "web":
        return "web_agent"
    return "research_agent"


def verifier_decision(state: AgentState) -> Literal["rag_agent", "web_agent", "research_agent", "end"]:
    if state.get("verifier_status") == "revise":
        return route_decision(state)
    return "end"


def build_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("rag_agent", rag_agent_node)
    workflow.add_node("web_agent", web_agent_node)
    workflow.add_node("research_agent", research_agent_node)
    workflow.add_node("verifier", verifier_node)

    workflow.add_edge(START, "supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        route_decision,
        {
            "rag_agent": "rag_agent",
            "web_agent": "web_agent",
            "research_agent": "research_agent",
        },
    )
    workflow.add_edge("rag_agent", "verifier")
    workflow.add_edge("web_agent", "verifier")
    workflow.add_edge("research_agent", "verifier")
    workflow.add_conditional_edges(
        "verifier",
        verifier_decision,
        {
            "rag_agent": "rag_agent",
            "web_agent": "web_agent",
            "research_agent": "research_agent",
            "end": END,
        },
    )

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


agent_graph = build_agent_graph()