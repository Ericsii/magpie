//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"errors"
	"fmt"
	"log"
	"math"
	"slices"
	"sync"
	"unsafe"
)

const (
	intermediate = 4 * hidden
	classes      = 21
)

// Model keeps weights, scratch storage and compiled pipelines across windows.
// Run and Close serialize access to the single set of mapped buffers.
type Model struct {
	Device               string
	DriverVersion        uint32
	Cooperative          MatrixTile
	mu                   sync.Mutex
	vk                   *vulkan
	inst                 *instance
	d                    *device
	buffers              []*buffer
	input, state, output *buffer
	steps                []grid
	cmd                  *command
	rows                 int
	failure              error
}

// Open returns nil, nil without a loader or a compute GPU. Probe and Open
// cannot share physical device handles: they belong to a particular instance.
// check runs on each newly built graph before it can serve requests.
func Open(dir string, w *Weights, check func(*Model) error) (*Model, error) {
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
	infos := m.inst.describe(devices)
	ok, err = selectGPU(infos, func(i int) error {
		info := infos[i]
		if err := checkDriver(dir, info.VendorID, info.DeviceID, info.DriverVersion); err != nil {
			return err
		}
		m.Device, m.DriverVersion = info.Name, info.DriverVersion
		err := tryProjection(info.Cooperative, func(tile MatrixTile) error {
			d, err := m.inst.createDevice(devices[i], uint32(info.ComputeQueue), tile)
			if err != nil {
				return err
			}
			m.d, m.Cooperative = d, tile
			if err = m.build(w); err == nil {
				err = check(m)
				if err != nil && tile.M == 0 {
					err = rejectedDevice{err}
				}
			}
			if err != nil {
				m.releaseDevice()
			}
			return err
		})
		if errors.Is(err, errDeviceLost) {
			return rejectedDevice{err}
		}
		return err
	})
	if !ok {
		return nil, err
	}
	return m, nil
}

// A rejected optional pipeline gets a fresh core device on the same GPU.
// Never retry a lost device or reuse a failed graph's packed tensors.
func tryProjection(tile MatrixTile, try func(MatrixTile) error) error {
	if tile.M != 0 {
		err := try(tile)
		if err == nil || errors.Is(err, errDeviceLost) {
			return err
		}
		log.Printf("pii: cooperative matrix unavailable, retrying generic Vulkan: %v", err)
	}
	return try(MatrixTile{})
}

// builder records the first initialization error. Everything allocated up
// to that point belongs to the model, including a partially built layer.
type builder struct {
	m                 *Model
	shared            map[*byte]*pipeline
	ranges, quantized *buffer
	staging           *buffer
	pending           []*buffer
	used              int
	err               error
}

func (b *builder) alloc(n int, usage, required uint32) *buffer {
	if b.err != nil {
		return nil
	}
	buf, err := b.m.d.newBuffer(n, usage, required)
	if err != nil {
		b.err = err
		return nil
	}
	b.m.buffers = append(b.m.buffers, buf)
	return buf
}

func (b *builder) scratch(n int) *buffer {
	return b.alloc(n, storageUsage, deviceLocal)
}

// Pack multiple tensors directly into one reusable staging allocation.
// flush waits for completion before we overwrite any part of it.
func (b *builder) weight(n int) (*buffer, []float32) {
	if b.err != nil {
		return nil, nil
	}
	if b.used+n > b.staging.elements {
		b.flush()
	}
	buf := b.alloc(n, storageUsage|transferDst, deviceLocal)
	if buf == nil {
		return nil, nil
	}
	start := b.used
	b.used += n
	b.pending = append(b.pending, buf)
	return buf, b.staging.data[start:b.used:b.used]
}

func (b *builder) flush() {
	if b.err != nil || b.used == 0 {
		return
	}
	d := b.m.d
	cmd, err := d.record(func(h commandHandle) {
		var region bufferCopy
		for _, dst := range b.pending {
			region.size = uint64(dst.elements) * 4
			copyBuffer(d.vkCmdCopyBuffer, h, b.staging.handle, dst.handle, &region)
			region.srcOffset += region.size
		}
		d.afterCopy(h)
	})
	if err != nil {
		b.err = err
		return
	}
	b.err = cmd.run()
	cmd.close()
	b.used, b.pending = 0, b.pending[:0]
}

func (b *builder) vector(x []float32, n int) *buffer {
	if b.err != nil {
		return nil
	}
	if len(x) != n {
		b.err = fmt.Errorf("Vulkan vector: got %d values, want %d", len(x), n)
		return nil
	}
	buf, data := b.weight(n)
	copy(data, x)
	return buf
}

func (b *builder) add(op operator, buffers ...*buffer) {
	if b.err != nil {
		return
	}
	// Each builder has a single immutable tile specialization per shader.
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
	if len(w.Values) != k*n || len(w.Scale) != n || len(w.Zero) != n || len(w.Bias) != n {
		b.err = fmt.Errorf("Vulkan: invalid %dx%d projection", k, n)
		return
	}
	if tile := b.m.Cooperative; tile.fits(uint32(k), uint32(n)) {
		b.projectPacked(x, out, w, k, n, tile)
		return
	}
	// Keep the integers centered. Store column scales after the weights
	// to stay within Vulkan's guaranteed four storage buffers per stage.
	weights, data := b.weight(k*n + n)
	if weights == nil {
		return
	}
	copy(data[k*n:], w.Scale)
	for c := range w.Scale {
		zp := w.Zero[c]
		col := data[c*k:][:k]
		for j, v := range w.Values[c*k:][:k] {
			col[j] = float32(int32(v) - zp)
		}
	}
	b.add(activationRange(maxTokens, uint32(k)), x, b.ranges)
	b.add(quantize(maxTokens, uint32(k)), x, b.ranges, b.quantized)
	b.add(quantizedLinear(maxTokens, uint32(k), uint32(n)), b.quantized, weights, b.vector(w.Bias, n), out)
}

// All centered INT8 weights are exact binary16 integers, including +/-255.
// Write directly into staging, two halves per 32-bit buffer word.
func packColumns(dst []float32, w Matrix, k int) {
	halves := unsafe.Slice((*uint16)(unsafe.Pointer(&dst[0])), len(dst)*2)
	for c, zp := range w.Zero {
		for j, v := range w.Values[c*k:][:k] {
			val := int32(v) - zp
			var bits uint16
			if val != 0 {
				f := math.Float32bits(float32(val))
				// Keep the sign and rebase the exponent from 127 to 15.
				bits = uint16(f>>16)&0x8000 | uint16(((f&0x7fffffff)-(112<<23))>>13)
			}
			halves[c*k+j] = bits
		}
	}
}

func (b *builder) projectPacked(x, out *buffer, w Matrix, k, n int, tile MatrixTile) {
	weights, data := b.weight(k * n / 2)
	if b.err != nil {
		return
	}
	packColumns(data, w, k)
	affine, params := b.weight(2 * n)
	if b.err != nil {
		return
	}
	for j, scale := range w.Scale {
		params[2*j], params[2*j+1] = scale, w.Bias[j]
	}
	b.add(activationRange(maxTokens, uint32(k)), x, b.ranges)
	b.add(packedQuantize(maxTokens, uint32(k), tile.M), x, b.ranges, b.quantized)
	b.add(cooperativeLinear(maxTokens, uint32(k), uint32(n), tile), b.quantized, weights, affine, out)
}

func (m *Model) build(w *Weights) error {
	b := builder{m: m, shared: make(map[*byte]*pipeline)}
	// The largest projection has intermediate columns, each with hidden
	// weights and a scale. Staging is gone before the first inference.
	staging, err := m.d.newBuffer(intermediate*(hidden+1), transferSrc, mapped)
	if err != nil {
		return err
	}
	defer staging.close()
	b.staging = staging
	b.ranges = b.scratch(256)
	words := maxTokens*intermediate + 1
	if m.Cooperative.M != 0 {
		// The smaller classifier still consumes the generic FP32 representation.
		words = max(maxTokens*hidden+1, int(packedSize(maxTokens, intermediate, m.Cooperative.M)))
	}
	b.quantized = b.scratch(words)
	m.input = b.alloc(maxTokens*hidden, transferSrc, mapped)
	m.state = b.alloc(maxTokens*hidden, storageUsage|transferDst, deviceLocal)
	m.output = b.alloc(maxTokens*classes, storageUsage, mapped)
	// Both residual paths need their input until normalization. The wider
	// workspace holds QKV, then the up projection after attention has read V.
	wide := b.scratch(maxTokens * intermediate)
	scores := b.scratch(heads * maxTokens * maxTokens)
	ctx, projected := b.scratch(maxTokens*hidden), b.scratch(maxTokens*hidden)
	for j := range w.Layers {
		l := &w.Layers[j]
		b.project(m.state, wide, l.QKV, hidden, 3*hidden)
		b.add(attention(maxTokens), wide, scores)
		b.add(softmax(maxTokens), scores)
		b.add(contextMix(maxTokens), scores, wide, ctx)
		b.project(ctx, projected, l.Attention, hidden, hidden)
		b.add(skipNorm(maxTokens), projected, m.state, b.vector(l.Gamma1, hidden), b.vector(l.Beta1, hidden))
		b.project(projected, wide, l.Up, hidden, intermediate)
		b.add(gelu(maxTokens, intermediate), wide, b.vector(l.Smooth, intermediate))
		b.project(wide, m.state, l.Down, intermediate, hidden)
		b.add(skipNorm(maxTokens), m.state, projected, b.vector(l.Gamma2, hidden), b.vector(l.Beta2, hidden))
		if b.err != nil {
			return fmt.Errorf("Vulkan layer %d: %w", j, b.err)
		}
	}
	b.project(m.state, m.output, w.Classifier, hidden, classes)
	b.flush()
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
	cmd, err := m.d.computeCommand(m.input, m.state, m.steps)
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
	m.releaseDevice()
	if m.inst != nil {
		m.inst.close()
	}
	m.vk.close()
	m.vk = nil
}

// Keep the instance alive while trying another physical device.
func (m *Model) releaseDevice() {
	m.failure, m.rows = nil, 0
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
	m.buffers, m.input, m.state, m.output = nil, nil, nil, nil
	if m.d != nil {
		m.d.close()
		m.d = nil
	}
}
