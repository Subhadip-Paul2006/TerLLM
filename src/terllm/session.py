"""The interactive session: one conversation with the agent, until the user leaves with Ctrl-D or `/exit`.

The conversation is kept by LangGraph's `InMemorySaver`, on one thread per conversation. Each turn starts from the
checkpoint the last answered turn left, so a turn that does not finish (Ctrl-C, no model available, no key) leaves
nothing behind: neither its question nor a tool call without its result reaches the model
again. `/clear` starts a new thread.

The agent is built on the first turn and kept, so its `FreeTierFailover` serves the session. The checkpointer, the
thread and the providers that refused their key belong to the session, not to the agent: `/model` builds the agent
again on the next turn with the conversation intact and the refused providers still skipped.

A line starting with `/` is a command and never reaches the model. `/model` pins one model for this session (its
model list becomes that one model, so a limit on it is reported instead of switching) or, with `auto`, goes back to
the priority order with failover. Any valid `provider/model` ID can be pinned, also one not in the config.

The agent can edit files and run commands in the folder `root`, each only after a yes: before a change, the session
shows it and asks. A command is shown in full with the folder it runs in; an edit as its path and a diff of at most
`MAX_SHOWN` lines of `MAX_SHOWN_CHARS` characters, every cut marked and counted in the question, where `a` shows the
whole diff. Everything shown is redacted and its control characters escaped, so it cannot fake lines on the
terminal. Only `y` or `yes` approves; anything else, Enter, Ctrl-C or Ctrl-D refuses that one change, the agent hears
so and the turn goes on: Ctrl-C while the agent works cancels it. A cancelled turn is rolled back like any other, but
the changes already made to files stay.

Answers stream as they are written; command output is printed when finished. Notices are printed dimmed, on lines of
their own, redacted and escaped as the changes are (`keys.shown`); errors are printed so too, line by line. Each
answer is followed by a dimmed line naming the model that gave it, and the bottom toolbar shows the model in use: the
pinned one, or `auto` and the model that answered last. Both come from `FreeTierFailover`, which reports the model of
each call that succeeded.
"""

from collections.abc import Callable, Iterable, Sequence
from difflib import unified_diff
from functools import partial
from pathlib import Path
from uuid import uuid4

from langchain.agents.middleware.human_in_the_loop import ActionRequest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, WordCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.output import Output

from terllm import report
from terllm.agent import CallLimitReached, answer
from terllm.config import ModelId
from terllm.keys import KeysError, StreamDisplay, shown
from terllm.middleware import NoModelAvailable, StreamInterrupted
from terllm.state import ModelStatus

PROMPT = "> "
PICK_PROMPT = "Model (number, ID or auto; Enter keeps it): "
AUTO = "auto"
QUESTIONS = {"edit_file": "Apply?", "shell": "Run?"}
MAX_SHOWN = 20
MAX_SHOWN_CHARS = 200
COMMANDS = {
    "/model": "pick a model to pin for this session; /model <id> pins it, /model auto goes back to failover",
    "/models": "the models your keys give access to",
    "/status": "each model: available or limited, until when, and requests today",
    "/clear": "start a new conversation",
    "/help": "this list",
    "/exit": "leave (Ctrl-D too)",
}


class Session:
    """One conversation over `models` in priority order.

    `build(models, notify=..., checkpointer=..., refused=..., answered=..., can_change=...)` builds the agent
    (`agent.build_agent` with its other arguments bound). `statuses(models)` returns the models' cooldowns and usage
    now; `providers(notify)` lists the providers' models (`report.list_providers` with its other arguments bound).
    `root` is the folder the agent works in. Everything goes to `output`.
    """

    def __init__(
        self,
        models: Sequence[ModelId],
        build: Callable[..., CompiledStateGraph],
        output: Output,
        statuses: Callable[[list[ModelId]], list[ModelStatus]],
        providers: Callable[[Callable[[str], None]], list[dict]],
        root: Path,
    ) -> None:
        self._priority = list(models)
        self._pinned: ModelId | None = None
        self._answered_by: ModelId | None = None
        self._build = build
        self._output = output
        self._statuses = statuses
        self._providers = providers
        self._root = root
        self._checkpointer = InMemorySaver()
        self._refused: dict[str, str] = {}
        self._agent: CompiledStateGraph | None = None
        self._config = self._new_thread()
        self._line_open = False
        self._display = StreamDisplay()
        self._ids = WordCompleter(lambda: [AUTO, *map(str, self._priority)], sentence=True)
        self._completer = _Completer(self._ids)

    @property
    def models(self) -> list[ModelId]:
        """The models in use: the pinned one, or the priority order."""
        return [self._pinned] if self._pinned else self._priority

    def toolbar(self) -> str:
        """The model in use, as the bottom toolbar shows it."""
        if self._pinned:
            return f"model: {self._pinned} (pinned)"
        if self._answered_by:
            return f"model: auto, {self._answered_by} answered last"
        return f"model: {AUTO}"

    def run(self, prompt: PromptSession) -> None:
        """Read questions and commands from `prompt` until Ctrl-D or `/exit`."""
        while True:
            try:
                text = prompt.prompt(PROMPT, completer=self._completer, bottom_toolbar=self.toolbar).strip()
            except KeyboardInterrupt:
                continue
            except EOFError:
                return
            if text.startswith("/"):
                if not self._command(text, prompt):
                    return
            elif text:
                self._turn(text, prompt)

    def _command(self, text: str, prompt: PromptSession) -> bool:
        """Run one slash command; False means leave."""
        name, _, argument = text.partition(" ")
        match name:
            case "/exit":
                return False
            case "/model":
                self._model(argument.strip(), prompt)
            case "/models":
                self._print(report.models_table(self._providers(self._notice)))
            case "/status":
                self._print(report.status_table(self._statuses(self._priority)))
            case "/clear":
                self._config = self._new_thread()
                self._notice("Started a new conversation.")
            case "/help":
                self._print(report.table([("COMMAND", "WHAT IT DOES"), *COMMANDS.items()]))
            case _:
                self._print(shown(f"Unknown command {name}: /help lists the commands."))
        return True

    def _model(self, argument: str, prompt: PromptSession) -> None:
        if not argument:
            rows = report.status_rows(self._statuses(self._priority))
            numbered = [("#", *rows[0])] + [(str(number), *row) for number, row in enumerate(rows[1:], 1)]
            self._print(report.table(numbered))
            self._print(shown(f"In use: {self._pinned} (pinned)") if self._pinned else "In use: automatic failover")
            try:
                argument = prompt.prompt(PICK_PROMPT, completer=self._ids).strip()
            except (KeyboardInterrupt, EOFError):
                return
            if not argument:
                return
        try:
            pinned = self._pick(argument)
        except ValueError as error:
            self._error(f"{error}: /model lists the models.")
            return
        if pinned != self._pinned:
            self._pinned = pinned
            self._agent = None
        if pinned:
            self._notice(f"Pinned {pinned} for this session: /model auto goes back to failover.")
        else:
            self._notice("Automatic failover over the models in priority order.")

    def _pick(self, text: str) -> ModelId | None:
        """The model `text` names by number or ID, or None for `auto`; raises `ValueError` when it names none."""
        if text == AUTO:
            return None
        if text.isdigit():
            if not 1 <= int(text) <= len(self._priority):
                raise ValueError(f"There is no model {text}")
            return self._priority[int(text) - 1]
        return ModelId.parse(text)

    def _turn(self, text: str, prompt: PromptSession) -> None:
        self._display = StreamDisplay()
        try:
            self._answer(text, prompt)
        except KeyboardInterrupt:
            self._notice("Cancelled.")
        except KeysError as error:
            self._error(str(error))
        except (CallLimitReached, StreamInterrupted) as error:
            self._notice(str(error))
        except NoModelAvailable as error:
            self._error(str(error))
            if self._pinned:
                self._notice(f"{self._pinned} is pinned, so nothing switches: /model auto goes back to failover.")
        else:
            self._finish_line()
            self._notice(f"— {self._answered_by}")

    def _answer(self, text: str, prompt: PromptSession) -> None:
        if self._agent is None:
            self._agent = self._build(
                self.models,
                notify=self._notice,
                checkpointer=self._checkpointer,
                refused=self._refused,
                answered=self._answered,
                can_change=True,
            )
        try:
            answer(self._agent, text, self._config, partial(self._approve, prompt), self._chunk)
        except BaseException:
            # Before the first answer there is no checkpoint to go back to: the thread holds only this failed turn.
            if "checkpoint_id" not in self._config.get("configurable", {}):
                self._config = self._new_thread()
            raise
        thread: RunnableConfig = {"configurable": {"thread_id": self._config.get("configurable", {})["thread_id"]}}
        self._config = self._agent.get_state(thread).config

    def _approve(self, prompt: PromptSession, actions: list[ActionRequest]) -> list[bool]:
        """Show each change and ask for it in turn; only `y` or `yes` approves."""
        decisions = []
        for action in actions:
            # The model's arguments are not checked before the tool runs: any may be missing or of another type.
            name, args = action["name"], {key: str(value) for key, value in action["args"].items()}
            hidden, full = "", []
            if name == "edit_file":
                self._print(f"Edit {shown(args.get('path', ''))}:")
                old, new = _lines(args.get("old", "")), _lines(args.get("new", ""))
                diff = [
                    f"  {shown(line)}" for line in list(unified_diff(old, new, lineterm=""))[2:] if line[:2] != "@@"
                ]
                hidden = self._show_cut(diff)
                full = diff if hidden else []
            else:
                self._print(f"Run in {shown(str(self._root))}:")
                for line in _lines(args.get("command", "")):
                    self._print(f"  {shown(line)}")
            if hidden:
                reply = self._ask(prompt, f"{QUESTIONS[name]} ({hidden}; a shows all) [y/N/a] ")
            else:
                reply = self._ask(prompt, f"{QUESTIONS[name]} [y/N] ")
            if full and reply in ("a", "all"):
                for line in full:
                    self._print(line)
                reply = self._ask(prompt, f"{QUESTIONS[name]} [y/N] ")
            decisions.append(reply in ("y", "yes"))
        return decisions

    def _show_cut(self, lines: list[str]) -> str:
        """Print at most `MAX_SHOWN` of `lines`, each cut after `MAX_SHOWN_CHARS` characters and marked `…`; returns
        what was left out, or an empty text when nothing was."""
        cut = 0
        for line in lines[:MAX_SHOWN]:
            if len(line) > MAX_SHOWN_CHARS:
                cut += 1
                line = f"{line[:MAX_SHOWN_CHARS]}…"
            self._print(line)
        more = len(lines) - MAX_SHOWN
        if more > 0:
            self._print(f"  ... {more} more lines")
        hidden = [f"{more} more lines" if more > 0 else "", f"{cut} cut short" if cut else ""]
        return ", ".join(part for part in hidden if part)

    def _ask(self, prompt: PromptSession, question: str) -> str:
        """The reply to `question`, lowercased; Ctrl-C and Ctrl-D reply nothing."""
        try:
            return prompt.prompt(question).strip().lower()
        except (KeyboardInterrupt, EOFError):
            return ""

    def _answered(self, model: ModelId) -> None:
        self._answered_by = model

    def _new_thread(self) -> RunnableConfig:
        return {"configurable": {"thread_id": uuid4().hex}}

    def _chunk(self, text: str) -> None:
        self._write_chunk(self._display.feed(text))

    def _write_chunk(self, safe: str) -> None:
        if safe:
            print_formatted_text(safe, end="", output=self._output)
            self._line_open = not safe.endswith("\n")

    def _finish_line(self) -> None:
        self._write_chunk(self._display.finish())
        if self._line_open:
            print_formatted_text("", output=self._output)
            self._line_open = False

    def _print(self, text: str) -> None:
        self._finish_line()
        print_formatted_text(text, output=self._output)

    def _error(self, text: str) -> None:
        """Print an error, each of its lines through `shown`."""
        for line in text.split("\n"):
            self._print(shown(line))

    def _notice(self, line: str) -> None:
        self._finish_line()
        print_formatted_text(FormattedText([("ansibrightblack", shown(line))]), output=self._output)


class _Completer(Completer):
    """Completes the commands, and after `/model ` the model IDs."""

    def __init__(self, ids: WordCompleter) -> None:
        self._commands = WordCompleter(list(COMMANDS), sentence=True)
        self._ids = ids

    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterable[Completion]:
        text = document.text_before_cursor
        if text.startswith("/model "):
            yield from self._ids.get_completions(Document(text.removeprefix("/model ").lstrip()), complete_event)
        elif " " not in text:
            yield from self._commands.get_completions(document, complete_event)


def _lines(text: str) -> list[str]:
    """The lines of `text`, split at newlines only, so a carriage return stays in its line to be shown escaped."""
    return text.removesuffix("\n").split("\n") if text else []
