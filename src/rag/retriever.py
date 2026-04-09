from pydantic import BaseModel, Field

class Resource(BaseModel):
    uri: str = Field(..., description="The URI of the resource")
    title: str = Field(..., description="The title of the resource")
    description: str | None = Field("", description="The description of the resource")