from pydantic import BaseModel, Field
from typing import Optional, List

class ChatMessage(BaseModel):
    role: str = Field(..., description="The role of the message sender (user or assistant)")
    content: str = Field(..., description="The content of the message, either a string or a list of content items")

class ChatRequest(BaseModel):
    thread_id: Optional[str] = Field('__default__', description="A specific conversation identifier")
    messages: Optional[List[ChatMessage]] = Field([], description="The message to send")