from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Optional
import logging
from app.core.manager import session_manager

logger = logging.getLogger(__name__)

router = APIRouter()

class SessionResponse(BaseModel):
    status: str

class InterviewRequest(BaseModel):
    user_answer: Optional[str] = None

class InterviewResponse(BaseModel):
    assistant_message: Optional[str] = None
    feedback: Optional[str] = None
    status: str
    details: Optional[str] = None

@router.post("/session/start")
async def start_session():
    try:
        session_manager.start_session()
        logger.info("Session started via API")
        return {"status": "started"}
    except Exception as e:
        logger.error(f"Failed to start session: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/session/stop", response_model=SessionResponse)
async def stop_session():
    """Stop the capture threads."""
    return session_manager.stop_session()

@router.post("/interview/next", response_model=InterviewResponse)
async def next_step(request: InterviewRequest):
    """
    Trigger the next step in the interview.
    Pass 'user_answer' if replying to a question.
    """
    result = await session_manager.advance_interview_step(request.user_answer)
    return result
