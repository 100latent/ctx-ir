"""Python bindings for ctx-ir, a context compiler for LLM agents.

    from ctx_ir import ContextBuilder, Turn

    first = (
        ContextBuilder("Anthropic", "claude-sonnet-5-5", irreversible_actions=True)
        .system("sys", "You are a careful billing assistant.")
        .user("Why was invoice 42 charged twice?")
        .compile()
    )
    # POST first.body to the provider, then add what came back:
    second = first.layout.append(Turn().assistant("It was a duplicate.").user("Refund it?"))

Nothing here does I/O. Labels, limits and checks all come from the Rust library; names such
as ``"ExternalWeb"`` are the ones it uses, so its docs and receipts read the same way.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Union

from ._errors import CtxIrError, ErrorKind
from ._native import handle as _handle

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = [
    "CacheExplanation",
    "Compiled",
    "ContextBuilder",
    "CtxIrError",
    "Delta",
    "ErrorKind",
    "Fact",
    "Image",
    "Layout",
    "Turn",
    "calibration_permille",
    "explain_cache",
]

Provider = Literal["Anthropic", "OpenAI", "OpenAiResponses", "Gemini"]
Priority = Literal["P0Critical", "P1High", "P2Normal", "P3Low"]
Provenance = Literal["TrustedDeterministic", "SenderSupplied", "ToolSupplied", "OutsideSupplied", "ExternalWeb"]
Disclosure = Literal["Public", "Internal", "TenantRestricted", "Confidential", "Secret"]
FactStatus = Literal["Verified", "Disputed", "Provisional"]

Reasoning = Literal[
    "ProviderDefault", "Off", "Minimal", "Low", "Medium", "High", "XHigh", "Max"
]

ToolLimit = Union[Literal["safe", "risky"], Provenance]
"""``safe`` tools may act on anything, web content included. ``risky`` tools may not act on
vendor or web content. A provenance is the most tainted content the tool may act on."""

Label = Union[
    Literal["external_web", "outside_supplied", "tool_output", "user_input", "app_state"],
    Mapping[str, Any],
]
"""Where content came from: a preset, or a mapping with at least ``authority`` and
``provenance`` (fields of the Rust ``SecurityLabel``). Both forms are ``Internal`` unless
the mapping sets ``disclosure``."""

ImageMime = Literal["image/png", "image/jpeg", "image/gif", "image/webp"]


@dataclass(frozen=True)
class Image:
    """An image. Build one with :meth:`from_bytes` or :meth:`from_url`."""

    _spec: Mapping[str, Any]

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: ImageMime) -> Image:
        """An image from its raw bytes. The format is checked when the context compiles."""
        encoded = base64.b64encode(data).decode("ascii")
        return cls({"base64": {"mime_type": mime_type, "data": encoded}})

    @classmethod
    def from_url(
        cls,
        url: str,
        mime_type: ImageMime | None = None,
        dimensions: tuple[int, int] | None = None,
    ) -> Image:
        """An ``https://`` image the provider fetches. Gemini needs ``mime_type``, and
        ``dimensions`` lowers the token estimate from the worst case."""
        return cls({"url": {"url": url, "mime_type": mime_type, "dimensions": dimensions}})


Content = Any
"""A string, an :class:`Image`, or anything ``json.dumps`` accepts."""


def _content(content: Content) -> dict[str, Any]:
    if isinstance(content, str):
        return {"text": content}
    if isinstance(content, Image):
        return {"image": content._spec}
    return {"json": content}


def _call(name: str, **arguments: Any) -> Any:
    request = {"call": name}
    request.update({k: v for k, v in arguments.items() if v is not None})
    return json.loads(_handle(json.dumps(request, allow_nan=False)))


@dataclass(frozen=True)
class Fact:
    """A verified fact to keep when compacting history."""

    id: str
    statement: str
    status: FactStatus = "Verified"


@dataclass(frozen=True)
class Delta:
    """A state change to add after the history, such as a new balance."""

    id: str
    content: Content
    label: Label


class Turn:
    """Conversation history in order. A new turn starts at each :meth:`user` call."""

    def __init__(self) -> None:
        self._history: list[dict[str, Any]] = []

    def _add(self, op: str, **fields: Any) -> Self:
        self._history.append({"op": op, **fields})
        return self

    def user(self, text: str, *, label: Label | None = None) -> Self:
        """What the user typed."""
        return self._add("user", text=text, label=label)

    def user_image(self, image: Image, *, label: Label | None = None) -> Self:
        """An image from the user, joined to the user text just before it."""
        return self._add("user_image", image=image._spec, label=label)

    def assistant_label(self, label: Label) -> Self:
        """Labels the model output added after this. See :meth:`Layout.reply_label`."""
        return self._add("assistant_label", label=label)

    def assistant(self, text: str) -> Self:
        """Earlier model output."""
        return self._add("assistant", text=text)

    def tool_call(self, call_id: str, tool_name: str, arguments: Mapping[str, Any]) -> Self:
        """A tool call the model made. ``arguments`` is the parsed object, not JSON text."""
        return self._add("tool_call", call_id=call_id, tool_name=tool_name, arguments=arguments)

    def tool_result(
        self,
        call_id: str,
        tool_name: str,
        content: Content,
        *,
        is_error: bool = False,
        label: Label | None = None,
    ) -> Self:
        """The answer to a tool call. Pass ``label="external_web"`` for tools that return
        text an outsider controls, so that it is redacted when it has to be."""
        return self._add(
            "tool_result",
            call_id=call_id,
            tool_name=tool_name,
            content=_content(content),
            is_error=is_error,
            label=label,
        )

    def reasoning(
        self,
        origin: Provider,
        text: str,
        *,
        signature: str | None = None,
        redacted: bool = False,
    ) -> Self:
        """Signed model reasoning, replayed unchanged to the provider it came from."""
        return self._add(
            "reasoning", origin=origin, text=text, signature=signature, redacted=redacted
        )

    def anthropic_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system: str | Sequence[Mapping[str, Any]] | None = None,
        tool_labels: Mapping[str, Label] | None = None,
    ) -> Self:
        """Imports an Anthropic Messages list. ``tool_labels`` labels results by tool name."""
        return self._add(
            "anthropic_messages",
            messages=messages,
            system=system,
            tool_labels=tool_labels or {},
        )

    def openai_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tool_labels: Mapping[str, Label] | None = None,
    ) -> Self:
        """Imports an OpenAI Chat Completions list. ``tool_labels`` labels results by tool
        name."""
        return self._add("openai_messages", messages=messages, tool_labels=tool_labels or {})


class ContextBuilder(Turn):
    """Everything that could go into a request. Settings left out use the Rust defaults."""

    def __init__(
        self,
        provider: Provider,
        model: str,
        *,
        tenant: str | None = None,
        execution: str | None = None,
        state_revision: int | None = None,
        context_window: int | None = None,
        budget: int | None = None,
        max_output_tokens: int | None = None,
        reasoning: Reasoning | int | None = None,
        irreversible_actions: bool | None = None,
        policy: Mapping[str, Any] | None = None,
        tool_permissions: Mapping[str, ToolLimit] | None = None,
        mixed_tool_rule: Literal["RedactContent", "RefuseCalls"] | None = None,
        disclosure: Disclosure | None = None,
        instruction_role: Literal["Developer", "System"] | None = None,
        opening_turn: str | None = None,
        context_profile: Literal["standard", "two_segment"] | Mapping[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop_sequences: Sequence[str] | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> None:
        """``irreversible_actions=True`` redacts web content. Set it for any run that can
        spend money, send messages or change data. ``policy`` changes other fields of the
        Rust ``AttemptPolicy``; a field it does not have is an error. ``disclosure`` is the
        sensitivity of everything added without a label (``Internal`` by default), here and
        in later turns; imported messages keep ``Internal``. Use ``instruction_role="System"``
        for OpenAI-compatible servers that run open models. ``opening_turn`` is sent as the
        user message when there is no conversation. ``reasoning`` is a level or a token
        budget; its room is reserved on top of ``max_output_tokens``."""
        super().__init__()
        self._units: list[dict[str, Any]] = []
        self._settings: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "tenant": tenant,
            "execution": execution,
            "state_revision": state_revision,
            "context_window": context_window,
            "budget": budget,
            "max_output_tokens": max_output_tokens,
            "reasoning": reasoning,
            "irreversible_actions": irreversible_actions,
            "policy": policy,
            "tool_permissions": tool_permissions,
            "mixed_tool_rule": mixed_tool_rule,
            "disclosure": disclosure,
            "instruction_role": instruction_role,
            "opening_turn": opening_turn,
            "context_profile": context_profile,
            "temperature": temperature,
            "top_p": top_p,
            "stop_sequences": stop_sequences,
            "extra_params": extra_params or {},
        }

    def _unit(self, op: str, **fields: Any) -> Self:
        self._units.append({"op": op, **fields})
        return self

    def system(self, id: str, text: str) -> Self:
        """Your own system prompt."""
        return self._unit("system", id=id, text=text)

    def org_policy(self, id: str, text: str) -> Self:
        """Tenant or organization rules."""
        return self._unit("org_policy", id=id, text=text)

    def playbook(self, id: str, text: str) -> Self:
        """Instructions for the role the agent plays."""
        return self._unit("playbook", id=id, text=text)

    def fact(self, id: str, statement: str, status: FactStatus = "Verified") -> Self:
        """A fact your application has checked."""
        return self._unit("fact", id=id, statement=statement, status=status)

    def tool(self, name: str, description: str, input_schema: Mapping[str, Any]) -> Self:
        """A tool definition, with a JSON Schema for its input."""
        return self._unit("tool", name=name, description=description, input_schema=input_schema)

    def memory(self, id: str, content: Content, priority: Priority = "P2Normal") -> Self:
        """Memory your application wrote. Dropped by priority when the budget is tight."""
        return self._unit("memory", id=id, content=_content(content), priority=priority)

    def retrieved(
        self,
        id: str,
        content: Content,
        provenance: Provenance,
        priority: Priority = "P2Normal",
    ) -> Self:
        """Search results, pages or documents. Use ``"ExternalWeb"`` for anything from the
        web."""
        return self._unit(
            "retrieved",
            id=id,
            content=_content(content),
            provenance=provenance,
            priority=priority,
        )

    def compile(self, *, token_scale: int | None = None) -> Compiled:
        """Compiles the request. ``token_scale`` corrects the token estimate, in
        thousandths; see :func:`calibration_permille`. The layout keeps using it."""
        context = {**self._settings, "units": self._units, "history": self._history}
        return Compiled._from(_call("compile", context=context, token_scale=token_scale))


@dataclass(frozen=True)
class Layout:
    """A compiled context to continue from. Store it with :meth:`to_json`, somewhere only
    you can write: ctx-ir detects damage, not forgery."""

    _json: str

    def to_json(self) -> str:
        """The layout as JSON text. Store the text itself; do not parse and re-write it."""
        return self._json

    @classmethod
    def from_json(cls, text: str) -> Layout:
        """A layout from :meth:`to_json`. It is checked when it is next used."""
        return cls(text)

    def with_token_scale(self, token_scale: int) -> Layout:
        """This layout with a new token scale, once billing shows the estimate is off. See
        :func:`calibration_permille`."""
        return Layout(_call("set_token_scale", layout=self._json, token_scale=token_scale))

    def append(self, turn: Turn | None = None, *, deltas: Sequence[Delta] = ()) -> Compiled:
        """Adds turns, then deltas, leaving the cached prefix untouched. Raises a
        ``budget`` error when they do not fit; :meth:`compact` first."""
        if isinstance(turn, ContextBuilder):
            raise TypeError("append takes a Turn, not a ContextBuilder")
        return self._next(
            "append",
            ops=turn._history if turn else [],
            deltas=[
                {"id": d.id, "content": _content(d.content), "label": d.label} for d in deltas
            ],
        )

    def compact(
        self,
        turns: int,
        summary_id: str,
        summary: str,
        *,
        facts: Sequence[Fact] = (),
        sources: Sequence[Label] = (),
    ) -> Compiled:
        """Replaces the oldest ``turns`` turns with a summary you wrote. The summary
        inherits the taint of what it replaces. If its author also read anything else, such as
        dropped content, pass the labels of that as ``sources``."""
        return self._next(
            "compact",
            turns=turns,
            summary_id=summary_id,
            summary=summary,
            sources=sources,
            facts=[{"id": f.id, "statement": f.statement, "status": f.status} for f in facts],
        )

    def authorize_tool_call(self, tool_name: str) -> None:
        """Raises a ``tool_refused`` error unless a call to this tool may run. With
        ``mixed_tool_rule="RefuseCalls"``, ask before you run **every** tool call, on the
        layout whose request the model answered."""
        _call("authorize_tool_call", layout=self._json, tool=tool_name)

    def reply_label(self, *sources: Label) -> dict[str, Any]:
        """The label of the model's reply to this request, which says how tainted the
        content it read was. For a tool's result, pass the tool's own label too."""
        label: dict[str, Any] = _call("reply_label", layout=self._json, sources=sources)
        return label

    def lower(self) -> Compiled:
        """The request for this layout again, for example after loading it."""
        return self._next("lower")

    def _next(self, name: str, **arguments: Any) -> Compiled:
        return Compiled._from(_call(name, layout=self._json, **arguments))


@dataclass(frozen=True)
class Compiled:
    """A provider request, and what is needed to continue from it."""

    body: bytes
    """The exact request body. Send these bytes: re-serializing them can break the prompt
    cache and no longer matches ``digest``."""
    digest: str
    """SHA-256 of ``body``."""
    measured_tokens: int
    """Estimated input tokens of the final request."""
    layout: Layout
    """Keep this to add the next turn."""
    cache: dict[str, Any]
    """Prompt-cache fingerprint, for :func:`explain_cache`."""
    receipt: dict[str, Any]
    """What happened. A full compile returns the Rust ``CompilationReceipt``: what was kept,
    redacted and dropped, and why. Later steps return the shorter ``StepReceipt``."""
    omitted_deltas: list[str]
    """IDs of deltas the policy left out."""

    @classmethod
    def _from(cls, result: dict[str, Any]) -> Compiled:
        return cls(
            body=result["body"].encode("utf-8"),
            digest=result["digest"],
            measured_tokens=result["measured_tokens"],
            layout=Layout(result["layout"]),
            cache=result["cache"],
            receipt=result["receipt"],
            omitted_deltas=result["omitted_deltas"],
        )


class CacheExplanation(TypedDict):
    prefix_preserved: bool
    summary: str
    unchanged_prefix_zones: int
    unchanged_history_entries: int
    appended_history_entries: int
    first_break: Any


def explain_cache(previous: Mapping[str, Any], next: Mapping[str, Any]) -> CacheExplanation:
    """Says why a prompt cache stopped hitting, given two ``Compiled.cache`` values."""
    result: CacheExplanation = _call("explain_cache", previous=previous, next=next)
    return result


def calibration_permille(estimated: int, actual: int) -> int:
    """The ``token_scale`` that maps ``Compiled.measured_tokens`` onto the input tokens the
    provider billed. Use the largest value seen over recent requests."""
    result: int = _call("calibration_permille", estimated=estimated, actual=actual)
    return result
