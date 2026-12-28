package ctxir;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.json.JsonWriteFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.json.JsonMapper;
import ctxir.internal.CtxIrWasm;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentLinkedDeque;
import run.endive.runtime.Instance;

/** Runs the Rust library, following the protocol described in ../js/wasm/src/lib.rs. */
final class Core {
    // NaN has to reach Rust as invalid JSON and be refused, not turn into the text "NaN".
    private static final JsonMapper JSON =
            JsonMapper.builder().disable(JsonWriteFeature.WRITE_NAN_AS_STRINGS).build();

    // An instance runs one call at a time and keeps no state between calls, so concurrent
    // callers each get their own and idle ones are reused.
    private static final int MAX_IDLE_INSTANCES = 32;
    private static final ConcurrentLinkedDeque<Instance> IDLE = new ConcurrentLinkedDeque<>();

    private Core() {}

    static JsonNode call(String name, Map<String, Object> args) {
        Map<String, Object> request = new LinkedHashMap<>(args);
        request.put("call", name);
        byte[] encoded;
        try {
            encoded = JSON.writeValueAsBytes(request);
        } catch (JsonProcessingException e) {
            throw new IllegalArgumentException("a value cannot be written as JSON: " + e.getOriginalMessage(), e);
        }

        Instance instance = IDLE.pollFirst();
        if (instance == null) {
            instance = Instance.builder(new CtxIrWasm()).build();
        }
        // If this throws, the instance is unusable and is dropped.
        byte[] response = handle(instance, encoded);
        if (IDLE.size() < MAX_IDLE_INSTANCES) {
            IDLE.addFirst(instance);
        }

        JsonNode node;
        try {
            node = JSON.readTree(response);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        JsonNode error = node.get("error");
        if (error != null) {
            JsonNode detailNode = error.get("detail");
            String detail = detailNode != null && detailNode.isTextual() ? detailNode.textValue() : null;
            JsonNode sf = error.get("budget_shortfall");
            CtxIrException.BudgetShortfall shortfall = sf != null && sf.isObject()
                    ? new CtxIrException.BudgetShortfall(
                            sf.get("required_tokens").longValue(), sf.get("usable_budget").longValue())
                    : null;
            throw new CtxIrException(error.get("kind").textValue(), error.get("message").textValue(), detail, shortfall);
        }
        return node.get("ok");
    }

    private static byte[] handle(Instance instance, byte[] request) {
        long pointer = instance.export("ctx_ir_alloc").apply(request.length)[0];
        instance.memory().write((int) pointer, request);
        long packed = instance.export("ctx_ir_handle").apply(pointer, request.length)[0];
        long address = packed >>> 32;
        long length = packed & 0xffff_ffffL;
        byte[] response = instance.memory().readBytes((int) address, (int) length);
        instance.export("ctx_ir_free").apply(address, length);
        return response;
    }
}
