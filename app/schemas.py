"""Request schema for the OpenAI-compatible chat completions endpoint.

We deliberately only validate the fields we need to operate on (`model`,
`messages`, `stream`) and pass everything else straight through to LiteLLM
untouched (`extra="allow"`), since this proxy's job is to intercept and
measure - not to reshape - the payload.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]] = Field(..., min_length=1)
    stream: bool = False
