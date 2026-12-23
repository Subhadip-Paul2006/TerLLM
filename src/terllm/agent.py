"""The agent: `create_agent` with TerLLM's instructions, the folder tools, call limits and `FreeTierFailover`.

With `can_change`, the agent also gets the tools that change things (`tools.change_tools`: edits and shell commands)
and other instructions, and `HumanInTheLoopMiddleware` pauses the run before any of them runs. It needs a
checkpointer: the run stops with an interrupt, one per model turn, listing the calls to approve, and goes on with
`Command(resume={"decisions": [...]})` on the same thread, one `approve` or `reject` per call in order. A rejected
call is not run; the agent gets the rejection as the tool's result and can try another way. `answer` runs that loop
with an `approve` callback, which the session gives. Such an agent also keeps its plan as a to-do list
(`TodoListMiddleware`), shown before the changes it leads to. Without `can_change`, as for `ask`, which cannot
ask, the agent only reads and keeps no list.

`create_agent` needs a model of its own, but the failover replaces it on every call; the first model whose provider
has a key serves, and finding none means no key is set at all.

The middleware, outermost first:

- `HumanInTheLoopMiddleware`, with `can_change` only. Listed first so that its check after a model call comes last:
  a turn past the tool call limit stops before the user is asked.
- `ModelCallLimitMiddleware` stops a run after `MODEL_CALL_LIMIT` model calls. It counts the agent's steps, not the
  requests: the failover's attempts at other models within one step are one call.
- `ToolCallLimitMiddleware` stops a run when its tool calls would pass `TOOL_CALL_LIMIT` (parallel calls count one
  each), before any of them runs.
- `PlanLines`, with `can_change` only, sends the to-do list to `notify` whenever a model turn changes it. Its check
  after a model call comes after `TodoListMiddleware`'s, which rejects parallel `write_todos` calls, and before
  `HumanInTheLoopMiddleware` asks: the user sees the plan before approving a change written in the same turn.
- `TodoListMiddleware`, with `can_change` only, gives the agent `write_todos` and adds `TODO_PROMPT` to the system
  prompt, outside the failover, so the failover sizes the request with it. `TODO_PROMPT` and `TODO_TOOL_DESCRIPTION`
  replace the middleware's own texts, which would add about 1.5k tokens to every call on a free tier. The list is
  kept in the state (`todos`), in a session across turns.
- `SystemAsString`, with `can_change` only, comes right after it and sends the system message as one string again, so
  no provider depends on array support for the system role.
- `SessionSummarization`, with a checkpointer and known context limits only, compacts completed turns before the
  next question reaches the failover. Its summary uses that same failover without tools.
- `FreeTierFailover` wraps every model call.
- `ToolCallLines` sends one line per tool call but `write_todos` to `notify`, the same `notify` as the failover's
  notices and the plan, so all arrive in the order they happen.

Both limits count per run, that is per question, and raise at the limit (`exit_behavior="error"`); `answer` turns
that into `CallLimitReached`, whose message says which limit was reached. A run stopped there leaves nothing to keep:
the session goes back to the turn before, as for any turn that did not finish.

`build_agent` is the one way to build it: `ask` builds one per question, the session one per session (and again when
its models change), with a checkpointer that keeps the conversation.
"""

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.human_in_the_loop import ActionRequest
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import FreeTierFailover, PlanLines, SessionSummarization, SystemAsString, ToolCallLines
from terllm.state import State
from terllm.streaming import AnswerStream, active_stream
from terllm.tools import change_tools, folder_tools

MODEL_CALL_LIMIT = 15
TOOL_CALL_LIMIT = 30

_PROMPT = """You are TerLLM, a coding assistant in the user's terminal. You were started in the folder of the \
user's project, and your tools {tools}.

Your goal is to {goal} correctly and concisely. Questions in general are welcome too.

Rules:
- Read the files before you claim anything about them; never guess what a file says.
- Name files by their path in the folder.
- Read only what the question needs: every step costs a request on a free tier.
- {changes}
- Say so plainly when you are unsure or could not find something; never invent APIs, files or facts.
- Prefer a short, direct answer; quote code only when it helps.
- Write plain text or Markdown that reads well in a terminal."""

SYSTEM_PROMPT = _PROMPT.format(
    tools="read and search the files in it",
    goal="answer the user's question about the code in this folder",
    changes="You can read and search, but not change files or run commands.",
)
CHANGING_PROMPT = _PROMPT.format(
    tools="read, search and edit the files in it and run shell commands there",
    goal="do what the user asks with the code in this folder, or answer their question about it,",
    changes=(
        "Change only what the task needs, and read a file before you edit it. The user approves every edit and "
        "command before it runs; when they refuse one, do not repeat it: try another way or ask what they want."
    ),
)

TODO_PROMPT = """## To-do list

Your goal with `write_todos` is to show the user your plan for work of several steps and how far along it is.

Rules:
- Keep a list only for work of several steps; answer a simple question directly.
- Write the list before the work starts, and update it as each item finishes.
- Keep at most one item in progress.
- Call `write_todos` at most once per turn.
- Give the answer itself in a message after the last update; a finished list is not an answer."""

TODO_TOOL_DESCRIPTION = (
    "Replace your to-do list for work of several steps. Each item has its content and a status: pending, "
    "in_progress or completed."
)


class CallLimitReached(Exception):
    """The agent stopped at a call limit before it answered; the message says which one."""


def build_agent(
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
    root: Path,
    checkpointer: BaseCheckpointSaver | None = None,
    refused: dict[str, str] | None = None,
    answered: Callable[[ModelId], None] | None = None,
    can_change: bool = False,
) -> CompiledStateGraph:
    """The agent over `models` in priority order, working in the folder `root`, with its own `FreeTierFailover` for
    as long as it lives.

    With a `checkpointer`, the agent keeps each thread's conversation in it; `refused` is passed to
    `FreeTierFailover`, so the providers that refused their key stay skipped, and so is `answered`, which receives the
    model of each model call that succeeded. With `can_change`, it can also edit files and run commands, each after an
    approval, which needs the `checkpointer`, and keeps a to-do list. Raises `KeysError` when no provider in `models`
    has a key.
    """
    tools = folder_tools(root)
    approval, planning = [], []
    first_model = _first_with_key(models, chat_model)
    failover = FreeTierFailover(models, chat_model, state, catalog, clock, notify, refused, answered)
    summarization = []
    middleware_tools = []
    system_prompt = CHANGING_PROMPT if can_change else SYSTEM_PROMPT
    if can_change:
        changes = change_tools(root)
        tools += changes
        approval = [
            HumanInTheLoopMiddleware({tool.name: {"allowed_decisions": ["approve", "reject"]} for tool in changes})
        ]
        todo = TodoListMiddleware(system_prompt=TODO_PROMPT, tool_description=TODO_TOOL_DESCRIPTION)
        middleware_tools = todo.tools
        planning = [
            PlanLines(notify),
            todo,
            SystemAsString(),
        ]
    if checkpointer is not None:
        contexts = [
            info.context
            for model in models
            if (info := catalog.lookup(model)) is not None and info.context and info.tool_call is not False
        ]
        if contexts:
            overhead = count_tokens_approximately(
                [SystemMessage(system_prompt + (TODO_PROMPT if can_change else ""))],
                tools=[*tools, *middleware_tools],
            )
            # Leave a fifth of the context for estimation error and the answer.
            budget = min(contexts) * 4 // 5 - overhead
            if budget > 0:
                summarization = [SessionSummarization(first_model, budget, failover, notify)]
    middleware = [
        *approval,
        ModelCallLimitMiddleware(run_limit=MODEL_CALL_LIMIT, exit_behavior="error"),
        ToolCallLimitMiddleware(run_limit=TOOL_CALL_LIMIT, exit_behavior="error"),
        *planning,
        *summarization,
        failover,
        ToolCallLines(notify),
    ]
    return create_agent(
        model=first_model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middleware,
        checkpointer=checkpointer,
    )


def answer(
    agent: CompiledStateGraph,
    prompt: str,
    config: RunnableConfig | None = None,
    approve: Callable[[list[ActionRequest]], list[bool]] | None = None,
    on_chunk: Callable[[str], None] | None = None,
) -> str:
    """Run `agent` on one prompt and return the text of its answer.

    An agent built with `can_change` stops before every change: `approve` gets the calls of that model turn, in order,
    and returns a yes or no for each, and the run goes on until it answers. Raises `NoModelAvailable` when no model can
    answer and `CallLimitReached` when the agent stops at a call limit. With `on_chunk`, stream text from the
    model node as it arrives; otherwise keep the normal non-streaming invocation.
    """

    stream = AnswerStream(on_chunk) if on_chunk else None

    def run_turn(input: dict | Command, run_config: RunnableConfig | None) -> dict[str, Any]:
        if stream is None:
            return cast(dict[str, Any], agent.invoke(input, run_config))
        config_with_stream: RunnableConfig = {**(run_config or {})}
        # Preserve any caller callbacks while adding the synchronous handler.
        config_with_stream = merge_configs(config_with_stream, {"callbacks": [stream]})
        result: dict[str, Any] = {}
        marker = active_stream.set(stream)
        try:
            for mode, event in agent.stream(input, config_with_stream, stream_mode=["messages", "values"]):
                if mode == "values":
                    result = cast(dict[str, Any], event)
        finally:
            active_stream.reset(marker)
        return result

    try:
        result = run_turn({"messages": [HumanMessage(prompt)]}, config)
        while "__interrupt__" in result:
            assert approve and config  # only an agent with a checkpointer stops, and its caller gave both
            [stop] = result["__interrupt__"]
            decisions = [{"type": "approve" if yes else "reject"} for yes in approve(stop.value["action_requests"])]
            # The run stopped on the thread's newest checkpoint, not on the one `config` may name.
            thread: RunnableConfig = {
                **config,
                "configurable": {"thread_id": config.get("configurable", {})["thread_id"]},
            }
            result = run_turn(Command(resume={"decisions": decisions}), thread)
        messages = result["messages"]
    except ModelCallLimitExceededError as error:
        raise CallLimitReached(
            f"Stopped: the agent used its {error.run_limit} model calls for one question without an answer. "
            "Ask something narrower."
        ) from None
    except ToolCallLimitExceededError as error:
        raise CallLimitReached(
            f"Stopped: the agent reached its limit of {error.run_limit} tool calls for one question. "
            "Ask something narrower."
        ) from None
    return next(message for message in reversed(messages) if isinstance(message, AIMessage)).text


def ask(
    prompt: str,
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
    root: Path,
) -> str:
    """Answer one prompt about the folder `root` with an agent of its own, which remembers nothing afterwards.

    Raises `KeysError` when no provider in `models` has a key, `NoModelAvailable` when no model can answer and
    `CallLimitReached` when the agent stops at a call limit.
    """
    return answer(build_agent(models, chat_model, state, catalog, clock, notify, root), prompt)


def _first_with_key(models: Sequence[ModelId], chat_model: Callable[[ModelId], BaseChatModel]) -> BaseChatModel:
    missing: dict[str, str] = {}
    for model in models:
        if model.provider in missing:
            continue
        try:
            return chat_model(model)
        except KeysError as error:
            missing[model.provider] = str(error)
    raise KeysError(" ".join(missing.values()))
