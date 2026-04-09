from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from src.server.chat_request import ChatRequest
from uuid import uuid4
from src.server.workflow_generator import astream_workflow_generator

router = APIRouter()

@router.get("/")
def read_root():
    return {"message": "Hello from Gem-seeker!"}


@router.post('/api/chat/stream')
def chat_stream(request: ChatRequest):
    thread_id = request.thread_id
    if thread_id == '__default__':
        thread_id = str(uuid4())
    print('🔥', request.messages, request.model_dump()['messages'])
    astream_workflow_generator(
        messages=request.model_dump()['messages'],
        thread_id=thread_id,
    )
    return StreamingResponse(
        content=_astream_workflow_generator(request),
        media_type="text/event-stream",
    )