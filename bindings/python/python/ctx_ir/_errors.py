from typing import Literal

ErrorKind = Literal[
    "request",
    "input",
    "import",
    "policy",
    "budget",
    "compaction",
    "state",
    "lowering",
    "tool_refused",
    "stale",
    "reply",
    "incomplete_stream",
    "provider",
]


class CtxIrError(Exception):
    """A context that ctx-ir refused. Branch on ``kind``.

    - ``request``: a setting or argument is misspelled or has the wrong type
    - ``input``: the content breaks a rule, such as an unanswered tool call or a bad image
    - ``import``: a provider message list could not be imported
    - ``policy``: the attempt policy refuses content that is required
    - ``budget``: the required content does not fit; compact the history or raise the budget
    - ``compaction``: the compaction is invalid
    - ``state``: a stored layout is damaged, was edited, or comes from an
      unsupported release
    - ``lowering``: the provider would reject the request
    - ``tool_refused``: the tool call may not run; see ``Layout.authorize_tool_call``
    - ``stale``: an instruction, policy or tool was read from a source that has changed;
      compile again with the new version
    - ``reply``: the model's reply has a shape or content that ctx-ir does not support, or
      says nothing
    - ``incomplete_stream``: the stream ended early; do not keep the reply
    - ``provider``: the provider answered with an error
    """

    kind: ErrorKind
    message: str
    detail: str | None
    budget_shortfall: tuple[int, int] | None

    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        detail: str | None = None,
        budget_shortfall: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(kind, message)
        self.kind = kind
        self.message = message
        self.detail = detail
        self.budget_shortfall = budget_shortfall

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"
