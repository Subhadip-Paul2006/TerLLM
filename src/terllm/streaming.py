"""Synchronously forward chat model text during LangGraph message streaming."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, LLMResult


class AnswerStream(BaseCallbackHandler):
    """Only model-node text belongs to the answer, never summary or tool-call chunks."""

    run_inline = True
    raise_error = True

    def __init__(self, emit: Callable[[str], None]) -> None:
        self.emit = emit
        self.runs: set[UUID] = set()
        self.streamed: set[UUID] = set()
        self.started = False

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if metadata and metadata.get("langgraph_node") == "model":
            self.runs.add(run_id)

    def on_llm_new_token(self, token, *, chunk=None, run_id: UUID, **kwargs: Any) -> None:
        if run_id in self.runs and isinstance(chunk, ChatGenerationChunk):
            message = chunk.message
            if isinstance(message, AIMessageChunk) and not message.tool_call_chunks and message.text:
                self.streamed.add(run_id)
                self.emit(message.text)
                self.started = True

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id not in self.runs or run_id in self.streamed:
            return
        # A model without token streaming still returns one answer.
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if (
                    isinstance(message, AIMessage)
                    and not message.tool_calls
                    and message.text
                    and message.response_metadata.get("finish_reason") != "error"
                ):
                    self.emit(message.text)
                    self.started = True


# Graph executor threads inherit the turn's context. The callback and failover
# see the same progress object, before a provider exception can trigger a retry.
active_stream: ContextVar[AnswerStream | None] = ContextVar("active_stream", default=None)
