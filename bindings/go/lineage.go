package ctxir

import "encoding/json"

// StaleAction says what to do with items that are out of date.
type StaleAction string

const (
	// Drop removes stale items. It is the default.
	Drop StaleAction = "Drop"
	// Flag keeps them and tells the model that they are out of date, which also keeps the
	// prompt cache.
	Flag StaleAction = "Flag"
)

// Lineage records which version of which source each item was read from, and what was derived
// from what. An item goes stale when its source changes or an item it was derived from does.
// The zero value is ready to use.
//
// Items are named by unit ID, delta ID, or an ID from [Compiled] PartIDs. Versions are any
// strings that change when the source does, such as a hash or an ETag.
type Lineage struct{ ops []op }

// MarshalJSON implements [json.Marshaler].
func (l Lineage) MarshalJSON() ([]byte, error) { return json.Marshal(append([]op{}, l.ops...)) }

func (l *Lineage) add(name string, fields op) {
	fields["op"] = name
	l.ops = append(l.ops, fields)
}

// Read records that item was read from source at version.
func (l *Lineage) Read(item, source, version string) {
	l.add("read", op{"item": item, "source": source, "version": version})
}

// Derived records that item was derived from parents.
func (l *Lineage) Derived(item string, parents ...string) {
	l.add("derived", op{"item": item, "parents": append([]string{}, parents...)})
}

// Current sets the version source has now. A source never mentioned counts as unchanged.
func (l *Lineage) Current(source, version string) {
	l.add("current", op{"source": source, "version": version})
}

// Removed records that source no longer exists.
func (l *Lineage) Removed(source string) { l.add("removed", op{"source": source}) }

// Invalidate marks item as out of date for some other reason.
func (l *Lineage) Invalidate(item string) { l.add("invalidate", op{"item": item}) }

// OnStale sets what happens to stale items.
func (l *Lineage) OnStale(action StaleAction) { l.add("on_stale", op{"action": action}) }

// StaleItem is an item that is out of date.
type StaleItem struct {
	ID string `json:"id"`
	// Causes has the form of the Rust StaleCause.
	Causes []json.RawMessage `json:"causes"`
}

// Stale lists items that are out of date, by what was done with them.
type Stale struct {
	Dropped []StaleItem `json:"dropped"`
	Flagged []StaleItem `json:"flagged"`
	// CurrentAgain lists items that were flagged earlier and are current again.
	CurrentAgain []string `json:"current_again"`
}

// RefreshSources records source versions and dependencies, and drops or flags what is out of
// date now. Stale in the result says what changed. Authorize the tool calls of a reply before
// you refresh the layout it answers.
func (l Layout) RefreshSources(lineage Lineage) (*Compiled, error) {
	return compiled("refresh_sources", map[string]any{"layout": l.text, "lineage": lineage})
}
