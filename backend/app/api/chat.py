import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.rate_limit import enforce_api_rate_limit
from app.db.session import get_db
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import User
from app.schemas.chat import ChatRequest, ChatResponse, Citation, build_retriever_filters
from app.services.generator import Generator

try:
    from app.services.retriever import HybridRetriever, RetrievalError
except ImportError:
    from app.services.retriever import HybridRetriever

    class RetrievalError(Exception):
        pass


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["chat"])

retriever = HybridRetriever()
generator = Generator()


def _to_citation_model(item: Dict[str, Any]) -> Citation:
    return Citation(
        chunk_id=item.get("chunk_id") or item.get("id"),
        paper_id=item.get("paper_id") or "",
        paper_title=item.get("paper_title") or "Unknown Paper",
        section=item.get("section"),
        page=item.get("page") if item.get("page") is not None else item.get("page_start"),
        page_start=item.get("page_start"),
        page_end=item.get("page_end"),
        chunk_text=item.get("chunk_text") or item.get("text") or "",
        relevance_score=item.get("relevance_score"),
        verified=bool(item.get("verified", True)),
    )


@router.post("/chat", response_model=ChatResponse)
def chat_with_papers(
    request: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(enforce_api_rate_limit),
):
    """
    Q&A endpoint: Retrieves relevant chunks using Hybrid Search & Reranking,
    generates answer with grounded citations, and records conversation history.
    """
    # 1. Manage Conversation & 2. Retrieve Latest Conversation History (most recent 6 messages)
    is_new_conv = False
    if request.conversation_id:
        conv = (
            db.query(Conversation)
            .filter(
                Conversation.id == request.conversation_id,
                Conversation.owner_id == current_user.id,
            )
            .first()
        )
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")

        latest_messages = (
            db.query(Message)
            .filter(Message.conversation_id == conv.id)
            .order_by(Message.created_at.desc())
            .limit(6)
            .all()
        )
        prev_messages = list(reversed(latest_messages))
        history = [{"role": m.role, "content": m.content} for m in prev_messages]
    else:
        is_new_conv = True
        conv = Conversation(
            id=str(uuid.uuid4()),
            owner_id=current_user.id,
            title=request.query[:80] + ("..." if len(request.query) > 80 else ""),
        )
        history = []

    # 3. Hybrid Retrieval & Rerank
    filters_dict = build_retriever_filters(request.filters, request.paper_ids) or {}
    filters_dict["owner_id"] = current_user.id

    try:
        retrieved_chunks = retriever.retrieve(
            query=request.query,
            filters=filters_dict,
            limit=request.top_k,
            apply_rerank=True,
        )
    except RetrievalError as exc:
        logger.error("Retrieval failure during chat: %s", exc)
        raise HTTPException(status_code=503, detail="Search index temporarily unavailable")

    # 4. Generate Grounded Answer
    gen_result = generator.generate_answer(
        query=request.query,
        retrieved_chunks=retrieved_chunks,
        conversation_history=history,
    )

    citations_resp = [_to_citation_model(c) for c in gen_result.get("citations", [])]
    retrieved_sources_resp = [
        _to_citation_model(c) for c in gen_result.get("retrieved_sources", [])
    ]
    unresolved_citations: List[str] = list(gen_result.get("unresolved_citations", []))
    faithfulness = gen_result.get("faithfulness", "High")
    generation_mode = gen_result.get("generation_mode", "gemini")

    # 5. Save Conversation (if new) & Messages to Database atomically
    now = datetime.now(timezone.utc)
    if is_new_conv:
        db.add(conv)
        db.flush()

    user_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=conv.id,
        role="user",
        content=request.query,
    )
    db.add(user_msg)

    chunk_ids = [c["id"] for c in retrieved_chunks]
    asst_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=conv.id,
        role="assistant",
        content=gen_result["answer"],
        citations=[c.model_dump() for c in citations_resp],
        chunks_used=chunk_ids,
    )
    db.add(asst_msg)
    conv.updated_at = now
    db.commit()

    return ChatResponse(
        conversation_id=conv.id,
        answer=gen_result["answer"],
        citations=citations_resp,
        retrieved_sources=retrieved_sources_resp,
        unresolved_citations=unresolved_citations,
        metadata={
            "chunks_retrieved": len(retrieved_chunks),
            "faithfulness": faithfulness,
            "generation_mode": generation_mode,
            "model_used": gen_result.get("model_used"),
        },
    )


@router.get("/conversations")
def list_conversations(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    List conversations ordered by latest activity.
    """
    return (
        db.query(Conversation)
        .filter(Conversation.owner_id == current_user.id)
        .order_by(Conversation.updated_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get conversation details and full message history.
    """
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
        .all()
    )

    return {
        "conversation": {
            "id": conv.id,
            "title": conv.title,
            "created_at": conv.created_at,
            "updated_at": conv.updated_at,
        },
        "messages": [
            {
                "id": msg.id,
                "role": msg.role,
                "content": msg.content,
                "citations": msg.citations,
                "created_at": msg.created_at,
            }
            for msg in messages
        ],
    }


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Delete a conversation and cascade delete its messages.
    """
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    db.delete(conv)
    db.commit()
    return {"message": "Conversation deleted successfully"}
