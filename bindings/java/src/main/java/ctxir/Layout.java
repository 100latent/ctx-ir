package ctxir;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A compiled context to continue from. Store {@link #json} somewhere only you can write:
 * ctx-ir detects damage, not forgery.
 *
 * @param json the text to store. Do not parse it and write it again. It is checked when it is
 *     next used.
 */
public record Layout(String json) {

    /** A state change to add after the history, such as a new balance. */
    public record Delta(String id, Object content, Label label) {}

    /** A fact to keep when compacting history. */
    public record Fact(String id, String statement, FactStatus status) {
        public Fact(String id, String statement) {
            this(id, statement, FactStatus.VERIFIED);
        }
    }

    /**
     * Adds turns, leaving the cached prefix untouched. Fails with
     * {@link CtxIrException.Kind#BUDGET} when they do not fit: {@link #compact} first.
     */
    public Compiled append(Turn turn) {
        return append(turn, List.of());
    }

    /** Adds turns, then deltas. {@code turn} may be null. */
    public Compiled append(Turn turn, List<Delta> deltas) {
        List<Map<String, Object>> specs = deltas.stream()
                .<Map<String, Object>>map(delta -> {
                    Map<String, Object> spec = new LinkedHashMap<>();
                    spec.put("id", delta.id());
                    spec.put("content", History.content(delta.content()));
                    spec.put("label", delta.label());
                    return spec;
                })
                .toList();
        return Compiled.from(
                call("append", Map.of("ops", turn == null ? List.of() : turn.history, "deltas", specs)));
    }

    /** Replaces the oldest turns with a summary, which inherits the taint of those turns. */
    public Compiled compact(int turns, String summaryId, String summary) {
        return compact(turns, summaryId, summary, List.of(), List.of());
    }

    /**
     * Replaces the oldest turns with a summary and facts to keep.
     *
     * @param sources labels of anything the summary's author read beyond the replaced turns
     */
    public Compiled compact(int turns, String summaryId, String summary, List<Fact> facts, List<Label> sources) {
        return Compiled.from(call(
                "compact",
                Map.of("turns", turns, "summary_id", summaryId, "summary", summary, "facts", facts, "sources", sources)));
    }

    /** The request for this layout again, for example after loading it. */
    public Compiled lower() {
        return Compiled.from(call("lower", Map.of()));
    }

    /**
     * This layout with a new token scale, once billing shows the estimate is off. See
     * {@link CtxIr#calibrationPermille}.
     */
    public Layout withTokenScale(int permille) {
        return new Layout(call("set_token_scale", Map.of("token_scale", permille)).textValue());
    }

    private JsonNode call(String name, Map<String, Object> args) {
        Map<String, Object> all = new LinkedHashMap<>(args);
        all.put("layout", json);
        return Core.call(name, all);
    }
}
