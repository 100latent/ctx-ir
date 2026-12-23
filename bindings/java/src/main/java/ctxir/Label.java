package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;
import java.util.Map;

/** Says where content came from. The presets are all Internal. */
public record Label(@JsonValue Object wire) {
    /** Text an outsider controls: web pages, search results, inbound mail. */
    public static final Label EXTERNAL_WEB = new Label("external_web");
    /** Content supplied from outside your organization. */
    public static final Label OUTSIDE_SUPPLIED = new Label("outside_supplied");
    public static final Label TOOL_OUTPUT = new Label("tool_output");
    public static final Label USER_INPUT = new Label("user_input");
    public static final Label APP_STATE = new Label("app_state");

    /**
     * A label from fields of the Rust {@code SecurityLabel}. {@code authority} and
     * {@code provenance} are required.
     */
    public static Label custom(Map<String, ?> fields) {
        return new Label(Map.copyOf(fields));
    }
}
