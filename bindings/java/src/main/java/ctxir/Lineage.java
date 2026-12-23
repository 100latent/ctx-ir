package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Which version of which source each item was read from, and what was derived from what. An item
 * goes stale when its source changes or an item it was derived from does.
 *
 * <p>Items are named by unit ID, delta ID, or an ID from {@link Compiled#partIds}. Versions are
 * any strings that change when the source does, such as a hash or an ETag.
 */
public final class Lineage {
    /** What to do with stale items. */
    public enum OnStale {
        /** Removes them. The default. */
        DROP("Drop"),
        /**
         * Keeps them and tells the model that they are out of date, which also keeps the prompt
         * cache.
         */
        FLAG("Flag");

        private final String wire;

        OnStale(String wire) {
            this.wire = wire;
        }

        /** The name the Rust library uses. */
        @JsonValue
        public String wire() {
            return wire;
        }
    }

    @JsonValue
    final List<Map<String, Object>> ops = new ArrayList<>();

    private Lineage add(String name, Object... fields) {
        ops.add(History.op(name, fields));
        return this;
    }

    /** {@code item} was read from {@code source} at {@code version}. */
    public Lineage read(String item, String source, String version) {
        return add("read", "item", item, "source", source, "version", version);
    }

    /** {@code item} was derived from {@code parents}. */
    public Lineage derived(String item, String... parents) {
        return add("derived", "item", item, "parents", List.of(parents));
    }

    /** The version {@code source} has now. A source never mentioned counts as unchanged. */
    public Lineage current(String source, String version) {
        return add("current", "source", source, "version", version);
    }

    /** {@code source} no longer exists. */
    public Lineage removed(String source) {
        return add("removed", "source", source);
    }

    /** {@code item} is out of date for some other reason. */
    public Lineage invalidate(String item) {
        return add("invalidate", "item", item);
    }

    /** What to do with stale items. */
    public Lineage onStale(OnStale action) {
        return add("on_stale", "action", action);
    }
}
