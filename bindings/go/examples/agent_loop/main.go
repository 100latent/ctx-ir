// Multi-turn agent loop with prompt-cache stability and automatic compaction.
//
// Run from bindings/go:
//
//	go run ./examples/agent_loop
package main

import (
	"encoding/json"
	"fmt"
	"log"
	"strconv"
	"strings"

	ctxir "github.com/100latent/ctx-ir/bindings/go"
)

type obj = map[string]any

type loopReceipt struct {
	Turns             int    `json:"turns"`
	KeptTurns         int    `json:"kept_turns"`
	UsableInputBudget uint32 `json:"usable_input_budget"`
}

func appendOrCompact(current *ctxir.Compiled, turns int, turn *ctxir.Turn, step int) (*ctxir.Compiled, error) {
	next, err := current.Layout.Append(turn)
	if err == nil || !ctxir.IsKind(err, ctxir.KindBudget) {
		return next, err
	}
	toCompact := turns - 1
	fmt.Printf("compacting %d turns: %s\n", toCompact, err)
	compacted, err := current.Layout.Compact(ctxir.Compaction{
		Turns:     toCompact,
		SummaryID: fmt.Sprintf("summary-%d", step),
		Summary:   "The user asked where their orders are. Every order so far has shipped.",
	})
	if err != nil {
		return nil, err
	}
	return compacted.Layout.Append(turn)
}

func main() {
	c := ctxir.New(ctxir.Anthropic, "claude-sonnet-5-5", ctxir.Settings{
		Tenant:          "acme",
		Execution:       "loop-1",
		Budget:          8_000,
		MaxOutputTokens: 1_024,
	})
	c.System("sys", "You are a support agent. Use tools when needed.")
	c.Tool("lookup_order", "Fetch an order by ID.", obj{
		"type":       "object",
		"properties": obj{"id": obj{"type": "string"}},
	})
	c.User("Where are my orders?")

	current, err := c.Compile()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("start: %d bytes, %d tokens\n", len(current.Body), current.MeasuredTokens)

	var startReceipt loopReceipt
	if err := json.Unmarshal(current.Receipt, &startReceipt); err != nil {
		log.Fatal(err)
	}
	turns := startReceipt.KeptTurns
	if turns == 0 {
		turns = 1
	}

	for step := 1; step <= 12; step++ {
		callID := fmt.Sprintf("call_%d", step)
		order := obj{
			"order":  step,
			"status": "shipped",
			"log":    strings.Repeat("in transit; ", 120),
		}
		var turn ctxir.Turn
		turn.ToolCall(callID, "lookup_order", obj{"id": strconv.Itoa(step)})
		turn.ToolResult(callID, "lookup_order", order)

		next, err := appendOrCompact(current, turns, &turn, step)
		if err != nil {
			log.Fatal(err)
		}
		cache, err := ctxir.ExplainCache(current.Cache, next.Cache)
		if err != nil {
			log.Fatal(err)
		}
		var receipt loopReceipt
		if err := json.Unmarshal(next.Receipt, &receipt); err != nil {
			log.Fatal(err)
		}
		fmt.Printf(
			"step %d: %d bytes, %d of %d tokens; %s\n",
			step,
			len(next.Body),
			next.MeasuredTokens,
			receipt.UsableInputBudget,
			cache.Summary,
		)
		current = next
		turns = receipt.Turns
	}
}
