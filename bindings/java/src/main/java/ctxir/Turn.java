package ctxir;

/** New history to add with {@link Layout#append}. */
public final class Turn extends History<Turn> {
    @Override
    Turn self() {
        return this;
    }
}
