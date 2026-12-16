//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"bytes"
	"fmt"
	"slices"
	"sync"
)

const (
	intermediate = 4 * hidden
	classes      = 21
)

// Model keeps weights, scratch storage and compiled pipelines across windows.
// Run and Close serialize access to the single set of mapped buffers.
type Model struct {
	Device        string
	DriverVersion uint32
	mu            sync.Mutex
	vk            *vulkan
	inst          *instance
	d             *device
	buffers       []*buffer
	input, output *buffer
	steps         []grid
	cmd           *command
	rows          int
	failure       error
}

// Open returns nil, nil without a loader or a compute GPU. Probe and Open
// cannot share physical device handles: they belong to a particular instance.
func Open(dir string, w *Weights) (*Model, error) {
	vk, err := openVulkan(loaderName)
	if err != nil || vk == nil {
		return nil, err
	}
	m := &Model{vk: vk}
	ok := false
	defer func() {
		if !ok {
			m.Close()
		}
	}()
	m.inst, err = vk.createInstance()
	if err != nil || m.inst == nil {
		return nil, err
	}
	devices, err := m.inst.physicalDevices()
	if err != nil {
		return nil, err
	}
	for _, pd := range devices {
		props := m.inst.properties(pd)
		family := computeQueue(m.inst.queueFamilies(pd))
		if !(Device{Type: props.deviceType, ComputeQueue: family}).ComputeGPU() {
			continue
		}
		if err = checkDriver(dir, props.vendorID, props.deviceID, props.driverVersion); err != nil {
			continue
		}
		m.d, err = m.inst.createDevice(pd, uint32(family))
		if err != nil {
			continue
		}
		name, _, _ := bytes.Cut(props.name[:], []byte{0})
		m.Device = string(name)
		m.DriverVersion = props.driverVersion
		if err := m.build(w); err != nil {
			return nil, err
		}
		ok = true
		return m, nil
	}
	return nil, err
}

// builder records the first initialization error. Everything allocated up
// to that point belongs to the model, including a partially built layer.
type builder struct {
	m                 *Model
	shared            map[*byte]*pipeline
	ranges, quantized *buffer
	err               error
}

func (b *builder) alloc(n int) *buffer {
	if b.err != nil {
		return nil
	}
	buf, err := b.m.d.newBuffer(n)
	if err != nil {
		b.err = err
		return nil
	}
	b.m.buffers = append(b.m.buffers, buf)
	return buf
}

func (b *builder) vector(x []float32, n int) *buffer {
	if b.err != nil {
		return nil
	}
	if len(x) != n {
		b.err = fmt.Errorf("Vulkan vector: got %d values, want %d", len(x), n)
		return nil
	}
	buf := b.alloc(n)
	if buf != nil {
		copy(buf.data, x)
	}
	return buf
}

func (b *builder) add(op operator, buffers ...*buffer) {
	if b.err != nil {
		return
	}
	key := &op.code[0]
	g, err := op.bindShared(b.m.d, b.shared[key], buffers...)
	if err != nil {
		b.err = err
		return
	}
	if b.shared[key] == nil {
		b.shared[key] = g.pipeline
	}
	b.m.steps = append(b.m.steps, g)
}

func (b *builder) project(x, out *buffer, w Matrix, k, n int) {
	if b.err != nil {
		return
	}
	if len(w.Values) != k*n || len(w.Scale) != n || len(w.Zero) != n {
		b.err = fmt.Errorf("Vulkan: invalid %dx%d projection", k, n)
		return
	}
	// Keep the integers centered. Store column scales after the weights
	// to stay within Vulkan's guaranteed four storage buffers per stage.
	weights := b.alloc(k*n + n)
	if weights == nil {
		return
	}
	copy(weights.data[k*n:], w.Scale)
	for c := range w.Scale {
		zp := w.Zero[c]
		col := weights.data[c*k:][:k]
		for j, v := range w.Values[c*k:][:k] {
			col[j] = float32(int32(v) - zp)
		}
	}
	b.add(activationRange(maxTokens, uint32(k)), x, b.ranges)
	b.add(quantize(maxTokens, uint32(k)), x, b.ranges, b.quantized)
	b.add(quantizedLinear(maxTokens, uint32(k), uint32(n)), b.quantized, weights, b.vector(w.Bias, n), out)
}

func (m *Model) build(w *Weights) error {
	b := builder{m: m, shared: make(map[*byte]*pipeline)}
	b.ranges = b.alloc(256)
	b.quantized = b.alloc(maxTokens*intermediate + 1)
	m.input = b.alloc(maxTokens * hidden)
	m.output = b.alloc(maxTokens * classes)
	// Both residual paths need their input until normalization. The wider
	// workspace holds QKV, then the up projection after attention has read V.
	wide := b.alloc(maxTokens * intermediate)
	scores := b.alloc(heads * maxTokens * maxTokens)
	ctx, projected := b.alloc(maxTokens*hidden), b.alloc(maxTokens*hidden)
	for j := range w.Layers {
		l := &w.Layers[j]
		b.project(m.input, wide, l.QKV, hidden, 3*hidden)
		b.add(attention(maxTokens), wide, scores)
		b.add(softmax(maxTokens), scores)
		b.add(contextMix(maxTokens), scores, wide, ctx)
		b.project(ctx, projected, l.Attention, hidden, hidden)
		b.add(skipNorm(maxTokens), projected, m.input, b.vector(l.Gamma1, hidden), b.vector(l.Beta1, hidden))
		b.project(projected, wide, l.Up, hidden, intermediate)
		b.add(gelu(maxTokens, intermediate), wide, b.vector(l.Smooth, intermediate))
		b.project(wide, m.input, l.Down, intermediate, hidden)
		b.add(skipNorm(maxTokens), m.input, projected, b.vector(l.Gamma2, hidden), b.vector(l.Beta2, hidden))
		if b.err != nil {
			return fmt.Errorf("Vulkan layer %d: %w", j, b.err)
		}
	}
	b.project(m.input, m.output, w.Classifier, hidden, classes)
	return b.err
}

// record changes only the live row count, not the descriptors. Cache one
// command so a long text's full windows share it without an unbounded cache.
func (m *Model) record(n int) error {
	if m.cmd != nil && m.rows == n {
		return nil
	}
	if m.cmd != nil {
		m.cmd.close()
		m.cmd = nil
	}
	for j := range m.steps {
		m.steps[j].resize(uint32(n))
	}
	cmd, err := m.d.newCommand(m.steps...)
	if err != nil {
		return err
	}
	m.cmd, m.rows = cmd, n
	return nil
}

// Run evaluates the encoder and classifier for one unpadded window. embed
// fills the input mapping synchronously and must not retain it.
func (m *Model) Run(n int, embed func([]float32)) ([]float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.vk == nil {
		return nil, ErrClosed
	}
	if m.failure != nil {
		return nil, m.failure
	}
	if n < 1 || n > maxTokens {
		return nil, fmt.Errorf("Vulkan: invalid window length %d", n)
	}
	if err := m.record(n); err != nil {
		m.failure = err
		return nil, err
	}
	embed(m.input.data[: n*hidden : n*hidden])
	if err := m.cmd.run(); err != nil {
		m.failure = err
		return nil, err
	}
	return slices.Clone(m.output.data[:n*classes]), nil
}

// Close waits for the last submission and releases bindings before the
// shared pipelines, then mapped buffers, device, instance and loader.
func (m *Model) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.vk == nil {
		return
	}
	if m.cmd != nil {
		m.cmd.close()
		m.cmd = nil
	}
	for j := len(m.steps) - 1; j >= 0; j-- {
		m.steps[j].pipeline.close()
	}
	m.steps = nil
	for _, b := range m.buffers {
		b.close()
	}
	m.buffers, m.input, m.output = nil, nil, nil
	if m.d != nil {
		m.d.close()
	}
	if m.inst != nil {
		m.inst.close()
	}
	m.vk.close()
	m.vk = nil
}
