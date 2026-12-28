package ctxir;

import java.util.HashMap;
import java.util.Map;

/**
 * The result of running one {@link Reply.ToolCall}.
 *
 * @param content text, an {@link Image}, or a value to write as JSON
 * @param label what the tool returns. Null means {@link Label#TOOL_OUTPUT}; use
 *     {@link Label#EXTERNAL_WEB} for text an outsider controls. The reply's own label is always
 *     added to it.
 * @param sources the version of each source the tool read
 */
public record ToolOutput(String callId, Object content, Label label, boolean isError, Map<String, String> sources) {
    public ToolOutput {
        sources = sources == null ? Map.of() : Map.copyOf(sources);
    }

    public ToolOutput(String callId, Object content) {
        this(callId, content, null, false, Map.of());
    }

    public ToolOutput(String callId, Object content, Label label) {
        this(callId, content, label, false, Map.of());
    }

    /** This output, read from {@code source} at {@code version}. */
    public ToolOutput readFrom(String source, String version) {
        Map<String, String> all = new HashMap<>(sources);
        all.put(source, version);
        return new ToolOutput(callId, content, label, isError, Map.copyOf(all));
    }
}
