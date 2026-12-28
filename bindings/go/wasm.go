package ctxir

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"sync"

	"github.com/tetratelabs/wazero"
	"github.com/tetratelabs/wazero/api"
)

//go:generate cargo build --locked --profile wasm --target wasm32-unknown-unknown -p ctx-ir-wasm --manifest-path ../Cargo.toml
//go:generate cp ../target/wasm32-unknown-unknown/wasm/ctx_ir.wasm ctx_ir.wasm

//go:embed ctx_ir.wasm
var wasmFile []byte

// The compiled module, built on first use and kept for the life of the process.
var load = sync.OnceValues(func() (*module, error) {
	ctx := context.Background()
	runtime := wazero.NewRuntime(ctx)
	compiled, err := runtime.CompileModule(ctx, wasmFile)
	if err != nil {
		return nil, fmt.Errorf("ctxir: loading WebAssembly: %w", err)
	}
	return &module{runtime: runtime, compiled: compiled}, nil
})

// module hands out instances. An instance runs one call at a time and holds no state
// between calls, so concurrent callers each get their own and idle ones are reused.
type module struct {
	runtime  wazero.Runtime
	compiled wazero.CompiledModule

	mu   sync.Mutex
	idle []api.Module
}

func (m *module) acquire(ctx context.Context) (api.Module, error) {
	m.mu.Lock()
	if n := len(m.idle); n > 0 {
		instance := m.idle[n-1]
		m.idle = m.idle[:n-1]
		m.mu.Unlock()
		return instance, nil
	}
	m.mu.Unlock()
	// An empty name lets many instances of one module coexist.
	return m.runtime.InstantiateModule(ctx, m.compiled, wazero.NewModuleConfig().WithName(""))
}

const maxIdleInstances = 32

func (m *module) release(instance api.Module) {
	m.mu.Lock()
	if len(m.idle) >= maxIdleInstances {
		m.mu.Unlock()
		_ = instance.Close(context.Background())
		return
	}
	m.idle = append(m.idle, instance)
	m.mu.Unlock()
}

// call runs one request and decodes the response into result.
func call(name string, args map[string]any, result any) error {
	args["call"] = name
	request, err := json.Marshal(args)
	if err != nil {
		return fmt.Errorf("ctxir: encoding the request: %w", err)
	}
	m, err := load()
	if err != nil {
		return err
	}
	ctx := context.Background()
	instance, err := m.acquire(ctx)
	if err != nil {
		return fmt.Errorf("ctxir: starting WebAssembly: %w", err)
	}
	response, err := handle(ctx, instance, request)
	if err != nil {
		// A trap leaves the instance unusable, so it does not go back in the pool.
		_ = instance.Close(ctx)
		return fmt.Errorf("ctxir: running WebAssembly: %w", err)
	}
	m.release(instance)

	var envelope struct {
		OK    json.RawMessage `json:"ok"`
		Error *Error          `json:"error"`
	}
	if err := json.Unmarshal(response, &envelope); err != nil {
		return fmt.Errorf("ctxir: decoding the response: %w", err)
	}
	if envelope.Error != nil {
		return envelope.Error
	}
	return json.Unmarshal(envelope.OK, result)
}

// handle follows the protocol described in ../js/wasm/src/lib.rs.
func handle(ctx context.Context, instance api.Module, request []byte) ([]byte, error) {
	size := uint64(len(request))
	allocated, err := instance.ExportedFunction("ctx_ir_alloc").Call(ctx, size)
	if err != nil {
		return nil, err
	}
	if !instance.Memory().Write(uint32(allocated[0]), request) {
		return nil, fmt.Errorf("request does not fit in memory")
	}
	packed, err := instance.ExportedFunction("ctx_ir_handle").Call(ctx, allocated[0], size)
	if err != nil {
		return nil, err
	}
	pointer, length := packed[0]>>32, packed[0]&0xffff_ffff
	view, ok := instance.Memory().Read(uint32(pointer), uint32(length))
	if !ok {
		return nil, fmt.Errorf("response is out of bounds")
	}
	// The view points into the instance's memory, which the next call overwrites.
	response := append([]byte(nil), view...)
	_, err = instance.ExportedFunction("ctx_ir_free").Call(ctx, pointer, length)
	return response, err
}
