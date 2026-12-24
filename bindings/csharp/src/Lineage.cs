using System.Text.Json;

namespace CtxIr;

/// <summary>
/// Which version of which source each item was read from, and what was derived from what. An item
/// goes stale when its source changes or an item it was derived from does.
/// </summary>
/// <remarks>
/// Items are named by unit ID, delta ID, or an ID from <see cref="Compiled.PartIds"/>. Versions are
/// any strings that change when the source does, such as a hash or an ETag.
/// </remarks>
public sealed class Lineage
{
    internal List<Dictionary<string, object?>> Items { get; } = [];

    private Lineage Add(string name, params (string, object?)[] fields)
    {
        Items.Add(Turn.Op(name, fields));
        return this;
    }

    /// <summary>The item was read from this version of a source.</summary>
    public Lineage Read(string item, string source, string version) =>
        Add("read", ("item", item), ("source", source), ("version", version));

    /// <summary>The item was derived from these items.</summary>
    public Lineage Derived(string item, params string[] parents) =>
        Add("derived", ("item", item), ("parents", parents));

    /// <summary>
    /// The version the source has now. A source never mentioned counts as unchanged.
    /// </summary>
    public Lineage Current(string source, string version) =>
        Add("current", ("source", source), ("version", version));

    /// <summary>The source no longer exists.</summary>
    public Lineage Removed(string source) => Add("removed", ("source", source));

    /// <summary>The item is out of date for some other reason.</summary>
    public Lineage Invalidate(string item) => Add("invalidate", ("item", item));

    /// <summary>What to do with stale items.</summary>
    public Lineage OnStale(StaleAction action) => Add("on_stale", ("action", action.ToString()));
}

/// <summary>An item that is out of date.</summary>
/// <param name="Id">The item.</param>
/// <param name="Causes">Why, in the form of the Rust <c>StaleCause</c>.</param>
public sealed record StaleItem(string Id, IReadOnlyList<JsonElement> Causes);

/// <summary>Items that are out of date, by what was done with them.</summary>
/// <param name="Dropped">Removed from the request.</param>
/// <param name="Flagged">Kept, and named to the model as out of date.</param>
/// <param name="CurrentAgain">Flagged earlier, and current again.</param>
public sealed record Stale(
    IReadOnlyList<StaleItem> Dropped, IReadOnlyList<StaleItem> Flagged, IReadOnlyList<string> CurrentAgain)
{
    internal static Stale From(JsonElement result) => new(
        Items(result.GetProperty("dropped")),
        Items(result.GetProperty("flagged")),
        Wire.Strings(result.GetProperty("current_again")));

    private static IReadOnlyList<StaleItem> Items(JsonElement array) =>
        [.. array.EnumerateArray().Select(item => new StaleItem(
            item.GetProperty("id").GetString()!, [.. item.GetProperty("causes").EnumerateArray()]))];
}
