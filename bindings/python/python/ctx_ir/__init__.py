"""Python bindings for ctx-ir, a context compiler for LLM agents.

    from ctx_ir import ContextBuilder, Turn

    first = (
        ContextBuilder("Anthropic", "claude-sonnet-5-5", irreversible_actions=True)
        .system("sys", "You are a careful billing assistant.")
        .user("Why was invoice 42 charged twice?")
        .compile()
    )
    # POST first.body to the provider, then add what came back:
    reply = first.layout.parse_reply(response_body)
    second = first.layout.append_reply(reply, then=Turn().user("Refund it?"))

Nothing here does I/O. Labels, limits and checks all come from the Rust library; names such
as ``"ExternalWeb"`` are the ones it uses, so its docs and receipts read the same way.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Union

from ._errors import CtxIrError, ErrorKind
from ._native import handle as _handle

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = [
    "Audio",
    "AudioMime",
    "CacheExplanation",
    "CompactionSettings",
    "Compiled",
    "Content",
    "ContextBuilder",
    "CtxIrError",
    "Delta",
    "Disclosure",
    "EraseResult",
    "ErrorKind",
    "Fact",
    "FactStatus",
    "GeminiCachedSplit",
    "Image",
    "ImageDetail",
    "ImageMime",
    "Label",
    "Layout",
    "Lineage",
    "Pdf",
    "Priority",
    "Provenance",
    "Provider",
    "Reasoning",
    "Reply",
    "ReplyStream",
    "Stale",
    "StreamDelta",
    "ToolCall",
    "ToolLimit",
    "ToolOutput",
    "Turn",
    "Usage",
    "calibration_permille",
    "compile_l0",
    "explain_cache",
    "sign_layout",
    "verify_signed_layout",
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
ImageDetail = Literal["Auto", "Low", "High"]
AudioMime = Literal[
    "audio/wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/ogg",
    "audio/flac",
    "audio/mp4",
    "audio/webm",
]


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

    def with_detail(self, detail: ImageDetail) -> Image:
        """Returns a copy of this image with the given provider detail tier."""
        kind, inner = next(iter(self._spec.items()))
        return Image({kind: {**inner, "detail": detail}})


@dataclass(frozen=True)
class Pdf:
    """A PDF document. Build one with :meth:`from_bytes`, :meth:`from_base64`, or :meth:`from_url`."""

    _spec: Mapping[str, Any]

    @classmethod
    def from_bytes(cls, data: bytes, page_count: int | None = None) -> Pdf:
        """A PDF document from raw bytes. The ``%PDF-`` signature is checked when compiling."""
        return cls.from_base64(base64.b64encode(data).decode("ascii"), page_count=page_count)

    @classmethod
    def from_base64(cls, data: str, page_count: int | None = None) -> Pdf:
        """A PDF document from base64 text, without a ``data:`` prefix."""
        inner: dict[str, Any] = {"data": data}
        if page_count is not None:
            inner["page_count"] = page_count
        return cls({"base64": inner})

    @classmethod
    def from_url(cls, url: str, page_count: int | None = None) -> Pdf:
        """An ``https://`` PDF document the provider fetches."""
        inner: dict[str, Any] = {"url": url}
        if page_count is not None:
            inner["page_count"] = page_count
        return cls({"url": inner})


@dataclass(frozen=True)
class Audio:
    """An audio clip. Build one with :meth:`from_bytes` or :meth:`from_base64`."""

    _spec: Mapping[str, Any]

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: AudioMime) -> Audio:
        """An audio clip from raw bytes. Container magic bytes are checked when compiling."""
        return cls.from_base64(base64.b64encode(data).decode("ascii"), mime_type=mime_type)

    @classmethod
    def from_base64(cls, data: str, mime_type: AudioMime) -> Audio:
        """An audio clip from base64 text, without a ``data:`` prefix."""
        return cls({"base64": {"mime_type": mime_type, "data": data}})


Content = Any
"""A string, an :class:`Image`, a :class:`Pdf`, an :class:`Audio`, or anything ``json.dumps`` accepts."""


def _content(content: Content) -> dict[str, Any]:
    if isinstance(content, str):
        return {"text": content}
    if isinstance(content, Image):
        return {"image": content._spec}
    if isinstance(content, Pdf):
        return {"pdf": content._spec}
    if isinstance(content, Audio):
        return {"audio": content._spec}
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


@dataclass(frozen=True)
class ToolOutput:
    """The result of running one :class:`ToolCall`."""

    call_id: str
    content: Content
    is_error: bool = False
    label: Label | None = None
    """What the tool returns; ``"tool_output"`` by default. Use ``"external_web"`` for text an
    outsider controls. The reply's own label is always added to it."""
    sources: Mapping[str, str] = field(default_factory=dict)
    """The version of each source the tool read, such as ``{"README.md": "sha-1"}``."""


class Lineage:
    """Which version of which source each item was read from, and what was derived from
    what. An item goes stale when its source changes or an item it was derived from does.

    Items are named by unit ID, delta ID, or an ID from :attr:`Compiled.part_ids`. Versions
    are any strings that change when the source does, such as a hash or an ETag."""

    def __init__(self) -> None:
        self._ops: list[dict[str, Any]] = []

    def _add(self, op: str, **fields: Any) -> Self:
        self._ops.append({"op": op, **fields})
        return self

    def read(self, item: str, source: str, version: str) -> Self:
        """``item`` was read from ``source`` at ``version``."""
        return self._add("read", item=item, source=source, version=version)

    def derived(self, item: str, *parents: str) -> Self:
        """``item`` was derived from ``parents``."""
        return self._add("derived", item=item, parents=parents)

    def current(self, source: str, version: str) -> Self:
        """The version ``source`` has now. A source never mentioned counts as unchanged."""
        return self._add("current", source=source, version=version)

    def removed(self, source: str) -> Self:
        """``source`` no longer exists."""
        return self._add("removed", source=source)

    def invalidate(self, item: str) -> Self:
        """``item`` is out of date for some other reason."""
        return self._add("invalidate", item=item)

    def on_stale(self, action: Literal["Drop", "Flag"]) -> Self:
        """``"Drop"`` (the default) removes stale items. ``"Flag"`` keeps them and tells the
        model that they are out of date, which also keeps the prompt cache."""
        return self._add("on_stale", action=action)


class Turn:
    """Conversation history in order. A new turn starts at each :meth:`user` call."""

    def __init__(self) -> None:
        self._history: list[dict[str, Any]] = []
        self._last = self._history
        """The list that holds the item just added."""

    def _add(self, op: str, **fields: Any) -> Self:
        self._history.append({"op": op, **fields})
        self._last = self._history
        return self

    def read_from(self, source: str, version: str) -> Self:
        """The item just added was read from ``source`` at ``version``. See
        :class:`Lineage`."""
        self._last.append({"op": "read_from", "source": source, "version": version})
        return self

    def derived_from(self, *parents: str) -> Self:
        """The item just added was derived from the items with these IDs."""
        self._last.append({"op": "derived_from", "parents": parents})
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

    def openai_responses_messages(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        instructions: str | None = None,
        tool_labels: Mapping[str, Label] | None = None,
    ) -> Self:
        """Imports an OpenAI Responses API item list. ``tool_labels`` labels results by tool
        name."""
        return self._add(
            "openai_responses_messages",
            items=items,
            instructions=instructions,
            tool_labels=tool_labels or {},
        )

    def gemini_contents(
        self,
        contents: Sequence[Mapping[str, Any]],
        *,
        system_instruction: Mapping[str, Any] | str | None = None,
        tool_labels: Mapping[str, Label] | None = None,
    ) -> Self:
        """Imports a Gemini ``contents`` list. ``tool_labels`` labels results by tool name."""
        return self._add(
            "gemini_contents",
            contents=contents,
            system_instruction=system_instruction,
            tool_labels=tool_labels or {},
        )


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
        context_profile: Literal["standard", "two_segment", "mcp_stable"]
        | Mapping[str, Any]
        | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop_sequences: Sequence[str] | None = None,
        extra_params: Mapping[str, Any] | None = None,
        structured_output: Mapping[str, Any] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        include_encrypted_reasoning: bool | None = None,
        reasoning_summary: Literal["Auto", "Concise", "Detailed"] | None = None,
        include_thoughts: bool | None = None,
        multimodal_tool_responses: bool | None = None,
        stream: bool | None = None,
        capabilities: Mapping[str, Any] | None = None,
        server_tools: Sequence[str | Mapping[str, Any]] | None = None,
        max_disclosure: Mapping[str, Disclosure] | None = None,
        lineage: Lineage | None = None,
    ) -> None:
        """``irreversible_actions=True`` redacts web content. Set it for any run that can
        spend money, send messages or change data. ``policy`` changes other fields of the
        Rust ``AttemptPolicy``; a field it does not have is an error. ``disclosure`` is the
        sensitivity of everything added without a label (``Internal`` by default), here and
        in later turns; imported messages keep ``Internal``. Use ``instruction_role="System"``
        for OpenAI-compatible servers that run open models. ``opening_turn`` is sent as the
        user message when there is no conversation. ``reasoning`` is a level or a token
        budget; its room is reserved on top of ``max_output_tokens``. ``lineage`` says which source
        versions are current and what to do with stale items."""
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
            "structured_output": structured_output,
            "tool_choice": tool_choice,
            "parallel_tool_calls": parallel_tool_calls,
            "include_encrypted_reasoning": include_encrypted_reasoning,
            "reasoning_summary": reasoning_summary,
            "include_thoughts": include_thoughts,
            "multimodal_tool_responses": multimodal_tool_responses,
            "stream": stream,
            "capabilities": capabilities,
            "server_tools": list(server_tools) if server_tools is not None else [],
            "max_disclosure": dict(max_disclosure) if max_disclosure is not None else None,
            "lineage": lineage._ops if lineage else [],
        }

    def _unit(self, op: str, **fields: Any) -> Self:
        self._units.append({"op": op, **fields})
        self._last = self._units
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

    def tool(
        self,
        name: str,
        description: str,
        input_schema: Mapping[str, Any],
        *,
        strict: bool = False,
    ) -> Self:
        """A tool definition, with a JSON Schema for its input."""
        fields: dict[str, Any] = {
            "name": name,
            "description": description,
            "input_schema": input_schema,
        }
        if strict:
            fields["strict"] = True
        return self._unit("tool", **fields)

    def memory(
        self,
        id: str,
        content: Content,
        priority: Priority = "P2Normal",
        *,
        label: Label | None = None,
    ) -> Self:
        """Memory your application wrote. Dropped by priority when the budget is tight."""
        fields: dict[str, Any] = {
            "id": id,
            "content": _content(content),
            "priority": priority,
        }
        if label is not None:
            fields["label"] = label
        return self._unit("memory", **fields)

    def retrieved(
        self,
        id: str,
        content: Content,
        provenance: Provenance,
        priority: Priority = "P2Normal",
        *,
        label: Label | None = None,
    ) -> Self:
        """Search results, pages or documents. Use ``"ExternalWeb"`` for anything from the
        web."""
        fields: dict[str, Any] = {
            "id": id,
            "content": _content(content),
            "provenance": provenance,
            "priority": priority,
        }
        if label is not None:
            fields["label"] = label
        return self._unit("retrieved", **fields)

    def compile(self, *, token_scale: int | None = None) -> Compiled:
        """Compiles the request. ``token_scale`` corrects the token estimate, in
        thousandths; see :func:`calibration_permille`. The layout keeps using it."""
        context = {**self._settings, "units": self._units, "history": self._history}
        return Compiled._from(_call("compile", context=context, token_scale=token_scale))


def _ops(turn: Turn | None) -> list[dict[str, Any]]:
    if isinstance(turn, ContextBuilder):
        raise TypeError("pass a Turn, not a ContextBuilder")
    return turn._history if turn else []


def _deltas(deltas: Sequence[Delta]) -> list[dict[str, Any]]:
    return [{"id": d.id, "content": _content(d.content), "label": d.label} for d in deltas]


@dataclass(frozen=True)
class ToolCall:
    """A tool call the model made. Nothing has checked it: see
    :meth:`Layout.authorize_tool_call`."""

    call_id: str
    tool_name: str
    arguments: Any


@dataclass(frozen=True)
class Usage:
    """Tokens billed, with every provider's fields mapped to the same meaning."""

    input_tokens: int
    """The whole prompt, cached or not."""
    cached_input_tokens: int
    """The part of ``input_tokens`` read from the cache."""
    cache_write_tokens: int
    """The part of ``input_tokens`` written to the cache, where it is reported."""
    output_tokens: int
    """Everything generated, reasoning included."""
    reasoning_tokens: int
    """The part of ``output_tokens`` spent on reasoning, where it is reported."""


@dataclass(frozen=True)
class Reply:
    """A model's reply. Store it with :meth:`to_json`, for example while its tools run."""

    text: str
    reasoning: str
    """Readable reasoning to show, where the provider returns any."""
    tool_calls: list[ToolCall]
    stop_reason: str
    """``EndTurn``, ``ToolUse``, ``StopSequence``, ``MaxTokens``, ``ContextWindowExceeded``,
    ``Refusal`` or ``Other``. More can be added."""
    other_stop_reason: str | None
    """The provider's own word, when ``stop_reason`` is ``Other``."""
    usage: Usage | None
    discarded_tool_calls: int
    """Calls left out because the reply was cut short or refused. They must not run."""
    label: dict[str, Any]
    """How tainted the reply is, for moving it into another request."""
    id: str | None
    model: str | None
    citations: list[dict[str, Any]] = field(default_factory=list)
    server_tool_exchanges: list[dict[str, Any]] = field(default_factory=list)
    _json: str = field(default="", repr=False)

    def to_json(self) -> str:
        """The reply as JSON text. Keep it where only you can write."""
        return self._json

    @classmethod
    def from_json(cls, text: str) -> Reply:
        """A reply from :meth:`to_json`."""
        return cls._from(_call("load_reply", reply=text))

    @classmethod
    def _from(cls, result: dict[str, Any]) -> Reply:
        usage = result.get("usage")
        calls = [
            ToolCall(
                call_id=call["call_id"],
                tool_name=call["tool_name"],
                arguments=call["arguments"],
            )
            for call in result["tool_calls"]
        ]
        return cls(
            text=result["text"],
            reasoning=result["reasoning"],
            tool_calls=calls,
            stop_reason=result["stop_reason"],
            other_stop_reason=result["other_stop_reason"],
            usage=(
                Usage(
                    input_tokens=usage["input_tokens"],
                    cached_input_tokens=usage["cached_input_tokens"],
                    cache_write_tokens=usage["cache_write_tokens"],
                    output_tokens=usage["output_tokens"],
                    reasoning_tokens=usage["reasoning_tokens"],
                )
                if usage
                else None
            ),
            discarded_tool_calls=result["discarded_tool_calls"],
            label=result["label"],
            id=result["id"],
            model=result["model"],
            _json=result["reply"],
            citations=list(result.get("citations") or ()),
            server_tool_exchanges=list(result.get("server_tool_exchanges") or ()),
        )


@dataclass(frozen=True)
class StreamDelta:
    """Text or tool-call progress to show while a reply is still arriving."""

    kind: Literal["text", "reasoning", "tool_call_start", "tool_call_arguments"]
    text: str = ""
    id: str | None = None
    name: str | None = None
    arguments_delta: str | None = None


class ReplyStream:
    """Reads a server-sent event stream. Pass in the bytes as the HTTP client reads them, in
    pieces of any size.

    Gemini streams events only with ``?alt=sse``. OpenAI Chat Completions reports usage only
    when the request sets ``stream_options``: pass
    ``extra_params={"stream_options": {"include_usage": True}}``."""

    def __init__(self, layout: str) -> None:
        self._layout = layout
        self._provider: Provider = _call("provider", layout=layout)
        self._received = bytearray()
        self._read = 0

    def push(self, data: bytes) -> list[StreamDelta]:
        """Takes the next bytes and returns the text and tool-call deltas they completed."""
        self._received += data
        # Only whole lines are sure to be whole characters.
        end = self._received.rfind(b"\n") + 1
        if b"\n" not in data or end <= self._read:
            return []
        raw = bytes(self._received[self._read : end])
        lines = raw.decode("utf-8", "replace")
        result = _call("stream_deltas", provider=self._provider, data=lines)
        consumed = result["consumed"]
        encoded = lines.encode("utf-8")
        if len(encoded) == len(raw):
            self._read += consumed
        elif consumed >= len(encoded):
            self._read = end
        else:
            # Map newline count back onto raw bytes (ASCII 0x0A never splits UTF-8).
            newlines = encoded[:consumed].count(b"\n")
            idx = 0
            for _ in range(newlines):
                pos = raw.find(b"\n", idx)
                if pos == -1:
                    idx = len(raw)
                    break
                idx = pos + 1
            self._read += idx
        out: list[StreamDelta] = []
        for delta in result.get("deltas") or ():
            kind = delta.get("kind")
            if kind in ("text", "reasoning"):
                out.append(StreamDelta(kind=kind, text=delta["text"]))
        for tool_delta in result.get("tool_deltas") or ():
            kind = tool_delta.get("kind")
            if kind == "tool_call_start":
                out.append(
                    StreamDelta(
                        kind="tool_call_start",
                        id=tool_delta.get("id"),
                        name=tool_delta.get("name"),
                    )
                )
            elif kind == "tool_call_arguments":
                out.append(
                    StreamDelta(
                        kind="tool_call_arguments",
                        id=tool_delta.get("id"),
                        arguments_delta=tool_delta.get("arguments_delta"),
                    )
                )
        return out

    def push_event(self, event: Mapping[str, Any]) -> list[StreamDelta]:
        """Takes one event that a client library has already decoded."""
        return self.push(f"data: {json.dumps(event, allow_nan=False)}\n\n".encode())

    def finish(self) -> Reply:
        """Ends the stream. Raises an ``incomplete_stream`` error when the connection closed
        too early."""
        body = self._received.decode("utf-8", "replace")
        return Reply._from(_call("parse_reply", layout=self._layout, body=body, stream=True))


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
        return self._next("append", ops=_ops(turn), deltas=_deltas(deltas))

    def parse_reply(self, body: str | bytes | Mapping[str, Any]) -> Reply:
        """Reads the model's reply to this request, as text or decoded. Parse it with the
        layout whose request you sent: that decides how far the reply is trusted."""
        if isinstance(body, Mapping):
            body = json.dumps(body, allow_nan=False)
        elif isinstance(body, bytes):
            body = body.decode("utf-8", "replace")
        return Reply._from(_call("parse_reply", layout=self._json, body=body))

    def stream_reply(self) -> ReplyStream:
        """Reads the reply to this request while it streams in."""
        return ReplyStream(self._json)

    def append_reply(
        self,
        reply: Reply,
        outputs: Sequence[ToolOutput] = (),
        *,
        then: Turn | None = None,
        deltas: Sequence[Delta] = (),
        derived_from: Sequence[str] = (),
    ) -> Compiled:
        """Adds the model's reply with the output of **every** tool it called, then
        ``then`` and ``deltas``. After a reply with no tool calls, wait for the user's next
        message and pass it as ``then``. ``derived_from`` names the items the reply is based
        on; it goes stale with them.

        On a ``budget`` error, :meth:`compact` and append the reply to the result."""
        return self._next(
            "append_reply",
            reply=reply._json,
            outputs=[
                {
                    "call_id": o.call_id,
                    "content": _content(o.content),
                    "is_error": o.is_error,
                    "label": o.label,
                    "sources": o.sources,
                }
                for o in outputs
            ],
            derived_from=derived_from,
            ops=_ops(then),
            deltas=_deltas(deltas),
        )

    def refresh_sources(self, lineage: Lineage) -> Compiled:
        """Records source versions and dependencies, and drops or flags what is out of date
        now. :attr:`Compiled.stale` says what changed. Authorize the tool calls of a reply
        **before** you refresh the layout it answers."""
        return self._next("refresh_sources", lineage=lineage._ops)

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

    def compaction_advice(
        self,
        settings: CompactionSettings | Mapping[str, Any] | None = None,
        incoming_tokens: int = 0,
    ) -> dict[str, Any]:
        """Reports whether and how far to compact before appending ``incoming_tokens``."""
        result: dict[str, Any] = _call(
            "compaction_advice",
            layout=self._json,
            settings=dict(settings) if settings is not None else {},
            incoming_tokens=incoming_tokens,
        )
        return result

    def fork_subagent(
        self,
        child_execution_id: str,
        *,
        allow_narrowed_tools: bool = False,
        allowed_tool_names: Sequence[str] = (),
        force_irreversible_actions: bool = False,
        force_blind_evaluation: bool = False,
        extra_caveats: Sequence[str | Mapping[str, Any]] = (),
        handover_units: Sequence[Mapping[str, Any]] = (),
        target_model_override: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Spawns a privilege-attenuated child L0 input JSON object from this layout."""
        result: dict[str, Any] = _call(
            "fork_subagent",
            layout=self._json,
            child_execution_id=child_execution_id,
            allow_narrowed_tools=allow_narrowed_tools,
            allowed_tool_names=list(allowed_tool_names),
            force_irreversible_actions=force_irreversible_actions,
            force_blind_evaluation=force_blind_evaluation,
            extra_caveats=list(extra_caveats),
            handover_units=list(handover_units),
            target_model_override=dict(target_model_override)
            if target_model_override is not None
            else None,
        )
        return result

    def fork_and_compile(
        self,
        child_execution_id: str,
        *,
        allow_narrowed_tools: bool = False,
        allowed_tool_names: Sequence[str] = (),
        force_irreversible_actions: bool = False,
        force_blind_evaluation: bool = False,
        extra_caveats: Sequence[str | Mapping[str, Any]] = (),
        handover_units: Sequence[Mapping[str, Any]] = (),
        target_model_override: Mapping[str, Any] | None = None,
        turn: Turn | None = None,
        deltas: Sequence[Delta] = (),
    ) -> Compiled:
        """Forks a privilege-attenuated child session, optionally appends ``turn``/``deltas``,
        and compiles it while preserving this layout's ``token_scale`` and ``disclosure``."""
        return self._next(
            "fork_and_compile",
            child_execution_id=child_execution_id,
            allow_narrowed_tools=allow_narrowed_tools,
            allowed_tool_names=list(allowed_tool_names),
            force_irreversible_actions=force_irreversible_actions,
            force_blind_evaluation=force_blind_evaluation,
            extra_caveats=list(extra_caveats),
            handover_units=list(handover_units),
            target_model_override=dict(target_model_override)
            if target_model_override is not None
            else None,
            ops=_ops(turn),
            deltas=_deltas(deltas),
        )

    def tighten_policy(self, policy: Mapping[str, Any]) -> Compiled:
        """Monotonically tightens this layout's ``AttemptPolicy`` and re-renders."""
        return self._next("tighten_policy", policy=dict(policy))

    def gemini_cached_split(
        self, cached_content_name: str, *, ttl_seconds: int | None = None
    ) -> GeminiCachedSplit:
        """Lowers a Gemini layout as an explicit ``cachedContents`` split."""
        result = _call(
            "gemini_cached_split",
            layout=self._json,
            cached_content_name=cached_content_name,
            ttl_seconds=ttl_seconds,
        )
        return GeminiCachedSplit(
            create_cached_content=result["create_cached_content"].encode("utf-8"),
            generate_content_suffix=result["generate_content_suffix"].encode("utf-8"),
            cached_prefix_digest=result["cached_prefix_digest"],
            layout=Layout(result["layout"]),
            receipt=result["receipt"],
        )

    def measure_turn(self, turn: Turn) -> int:
        """Estimates the tokens for ``turn`` using this layout's oracle."""
        result = _call("measure_turn", layout=self._json, ops=_ops(turn))
        tokens: int = result["tokens"]
        return tokens

    def erase(
        self, *, key_ids: Sequence[str] = (), subjects: Sequence[str] = ()
    ) -> EraseResult:
        """Transitively erases matching key IDs and subjects from this layout."""
        result = _call(
            "erase",
            layout=self._json,
            key_ids=list(key_ids),
            subjects=list(subjects),
        )
        return EraseResult(layout=Layout(result["layout"]), report=result["report"])

    def _next(self, name: str, **arguments: Any) -> Compiled:
        return Compiled._from(_call(name, layout=self._json, **arguments))


@dataclass(frozen=True)
class GeminiCachedSplit:
    """Result of :meth:`Layout.gemini_cached_split`."""

    create_cached_content: bytes
    generate_content_suffix: bytes
    cached_prefix_digest: str
    layout: Layout
    receipt: dict[str, Any]


@dataclass(frozen=True)
class EraseResult:
    """Result of :meth:`Layout.erase`."""

    layout: Layout
    report: dict[str, Any]


@dataclass(frozen=True)
class Stale:
    """Items that are out of date, by what was done with them. Each item has an ``id`` and
    ``causes``, in the form of the Rust ``StaleItem``."""

    dropped: list[dict[str, Any]]
    flagged: list[dict[str, Any]]
    current_again: list[str]
    """Flagged earlier, and current again."""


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
    part_ids: list[str]
    """IDs of the history parts this call added, in order, for :class:`Lineage`."""
    stale: Stale
    """What this call dropped or flagged as out of date."""

    @classmethod
    def _from(cls, result: dict[str, Any]) -> Compiled:
        stale_data = result["stale"]
        return cls(
            body=result["body"].encode("utf-8"),
            digest=result["digest"],
            measured_tokens=result["measured_tokens"],
            layout=Layout(result["layout"]),
            cache=result["cache"],
            receipt=result["receipt"],
            omitted_deltas=result["omitted_deltas"],
            part_ids=result["part_ids"],
            stale=Stale(
                dropped=stale_data["dropped"],
                flagged=stale_data["flagged"],
                current_again=stale_data["current_again"],
            ),
        )


class CompactionSettings(TypedDict, total=False):
    """Thresholds for :meth:`Layout.compaction_advice`. Omitted fields use Rust defaults."""

    trigger_bp: int
    target_bp: int
    keep_recent_turns: int
    summary_tokens: int
    min_saving_bp: int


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


def compile_l0(
    l0_input: Mapping[str, Any], *, token_scale: int | None = None
) -> Compiled:
    """Compiles a raw ``L0ContextInput`` JSON object (e.g. from ``Layout.fork_subagent``)."""
    return Compiled._from(_call("compile_l0", input=dict(l0_input), token_scale=token_scale))


def sign_layout(
    layout: Layout, key: bytes, *, key_id: str | None = None
) -> str:
    """Authenticates a layout string using HMAC-SHA256 (HS256)."""
    key_b64 = base64.b64encode(key).decode("ascii")
    envelope = _call("sign_layout", layout=layout.to_json(), key_b64=key_b64, key_id=key_id)
    return json.dumps(envelope, separators=(",", ":"))


def verify_signed_layout(envelope: str, key: bytes) -> Layout:
    """Verifies an HMAC-SHA256 signed layout envelope returned by :func:`sign_layout`."""
    key_b64 = base64.b64encode(key).decode("ascii")
    payload: str = _call("verify_signed_layout", envelope=envelope, key_b64=key_b64)
    return Layout(payload)
