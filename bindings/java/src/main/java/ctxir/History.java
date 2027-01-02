package ctxir;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Conversation history in order. A new turn starts at each {@code user} call.
 *
 * <p>Arguments typed {@code Object} take a {@link String}, an {@link Image} where the method
 * says so, or any value Jackson can write as JSON.
 */
public abstract sealed class History<T extends History<T>> permits ContextBuilder, Turn {
    final List<Map<String, Object>> history = new ArrayList<>();
    /** The list that holds the item just added. */
    List<Map<String, Object>> last = history;

    History() {}

    abstract T self();

    static Map<String, Object> op(String name, Object... fields) {
        Map<String, Object> op = new LinkedHashMap<>();
        op.put("op", name);
        for (int i = 0; i < fields.length; i += 2) {
            if (fields[i + 1] != null) {
                op.put((String) fields[i], fields[i + 1]);
            }
        }
        return op;
    }

    static Map<String, Object> content(Object value) {
        Map<String, Object> content = new LinkedHashMap<>();
        String key = value instanceof String
                ? "text"
                : value instanceof Image
                        ? "image"
                        : value instanceof Pdf ? "pdf" : value instanceof Audio ? "audio" : "json";
        content.put(key, value);
        return content;
    }

    private T add(String name, Object... fields) {
        history.add(op(name, fields));
        last = history;
        return self();
    }

    /** The item just added was read from {@code source} at {@code version}. See {@link Lineage}. */
    public T readFrom(String source, String version) {
        last.add(op("read_from", "source", source, "version", version));
        return self();
    }

    /** The item just added was derived from the items with these IDs. */
    public T derivedFrom(String... parents) {
        last.add(op("derived_from", "parents", List.of(parents)));
        return self();
    }

    /** What the user typed. */
    public T user(String text) {
        return add("user", "text", text);
    }

    public T user(String text, Label label) {
        return add("user", "text", text, "label", label);
    }

    /** An image from the user, joined to the user text just before it. */
    public T userImage(Image image) {
        return add("user_image", "image", image);
    }

    public T userImage(Image image, Label label) {
        return add("user_image", "image", image, "label", label);
    }

    /** Labels the model output added after this. See {@link Layout#replyLabel}. */
    public T assistantLabel(Label label) {
        return add("assistant_label", "label", label);
    }

    /** Earlier model output. */
    public T assistant(String text) {
        return add("assistant", "text", text);
    }

    /** A tool call the model made. {@code arguments} is the parsed object, not JSON text. */
    public T toolCall(String callId, String toolName, Object arguments) {
        return add("tool_call", "call_id", callId, "tool_name", toolName, "arguments", arguments);
    }

    /** The answer to a tool call: text, an {@link Image}, or a value to write as JSON. */
    public T toolResult(String callId, String toolName, Object result) {
        return toolResult(callId, toolName, result, null, false);
    }

    /**
     * The answer to a tool call. Use {@link Label#EXTERNAL_WEB} for tools that return text an
     * outsider controls, so that it is redacted when it has to be.
     */
    public T toolResult(String callId, String toolName, Object result, Label label) {
        return toolResult(callId, toolName, result, label, false);
    }

    /** The answer to a tool call. A null label means {@link Label#TOOL_OUTPUT}. */
    public T toolResult(String callId, String toolName, Object result, Label label, boolean isError) {
        return add(
                "tool_result",
                "call_id", callId,
                "tool_name", toolName,
                "content", content(result),
                "label", label,
                "is_error", isError);
    }

    /**
     * Signed model reasoning, replayed unchanged to the provider it came from.
     * {@code signature} may be null.
     */
    public T reasoning(Provider origin, String text, String signature, boolean redacted) {
        return add("reasoning", "origin", origin, "text", text, "signature", signature, "redacted", redacted);
    }

    /** Imports an Anthropic Messages list. {@code system} may be null. */
    public T anthropicMessages(Object messages, Object system, Map<String, Label> toolLabels) {
        return add("anthropic_messages", "messages", messages, "system", system, "tool_labels", toolLabels);
    }

    /** Imports an OpenAI Chat Completions list. {@code toolLabels} is by tool name. */
    public T openAiMessages(Object messages, Map<String, Label> toolLabels) {
        return add("openai_messages", "messages", messages, "tool_labels", toolLabels);
    }

    /** Imports an OpenAI Responses API item list. {@code instructions} and {@code toolLabels} may be null. */
    public T openAiResponsesMessages(Object items, Object instructions, Map<String, Label> toolLabels) {
        return add(
                "openai_responses_messages",
                "items", items,
                "instructions", instructions,
                "tool_labels", toolLabels);
    }

    /** Imports a Gemini {@code contents} list. {@code systemInstruction} and {@code toolLabels} may be null. */
    public T geminiContents(Object contents, Object systemInstruction, Map<String, Label> toolLabels) {
        return add(
                "gemini_contents",
                "contents", contents,
                "system_instruction", systemInstruction,
                "tool_labels", toolLabels);
    }
}
