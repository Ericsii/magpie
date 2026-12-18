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
	ids                  *buffer
	vocab                int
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

func (b *builder) uploadBytes(raw []uint8) *buffer {
	if b.err != nil {
		return nil
	}
	words := len(raw) / 4
	b.flush()
	dst := b.alloc(words, storageUsage|transferDst, deviceLocal)
	if dst == nil {
		return nil
	}
	d := b.m.d
	chunkWords := b.staging.elements
	for off := 0; off < words && b.err == nil; off += chunkWords {
		n := min(chunkWords, words-off)
		dstBytes := unsafe.Slice((*byte)(unsafe.Pointer(&b.staging.data[0])), n*4)
		copy(dstBytes, raw[off*4:(off+n)*4])
		region := bufferCopy{dstOffset: uint64(off) * 4, size: uint64(n) * 4}
		cmd, err := d.record(func(h commandHandle) {
			copyBuffer(d.vkCmdCopyBuffer, h, b.staging.handle, dst.handle, &region)
			d.afterCopy(h)
		})
		if err != nil {
			b.err = err
			return nil
		}
		b.err = cmd.run()
		cmd.close()
	}
	return dst
}

func (b *builder) addEmbedding(e Embedding, state *buffer, fp16 bool) {
	if b.err != nil || len(e.Word) == 0 {
		return
	}
	if len(e.Word)%hidden != 0 || len(e.WordScale) != hidden || len(e.WordZero) != hidden ||
		len(e.Type) < hidden || len(e.Gamma) != hidden || len(e.Beta) != hidden || len(e.PosIDs) < maxTokens {
		b.err = errors.New("Vulkan: invalid embedding tables")
		return
	}
	b.m.vocab = len(e.Word) / hidden
	b.m.ids = b.alloc(maxTokens, storageUsage, mapped)
	wordBuf := b.uploadBytes(e.Word)
	tblWords := 4*hidden + maxTokens*hidden
	tblBuf, tbl := b.weight(tblWords)
	if b.err != nil {
		return
	}
	copy(tbl[0:hidden], e.WordScale)
	for i, zp := range e.WordZero {
		tbl[hidden+i] = float32(zp)
	}
	copy(tbl[2*hidden:3*hidden], e.Gamma)
	copy(tbl[3*hidden:4*hidden], e.Beta)
	for t := range maxTokens {
		posOff := int(e.PosIDs[t]) * hidden
		if posOff < 0 || posOff+hidden > len(e.Pos) {
			b.err = errors.New("Vulkan: position id out of range")
			return
		}
		dst := tbl[4*hidden+t*hidden : 4*hidden+(t+1)*hidden]
		pos := e.Pos[posOff : posOff+hidden]
		for i := range hidden {
			dst[i] = pos[i] + e.Type[i]
		}
	}
	if fp16 {
		b.add(embedNormFP16(maxTokens, uint32(len(e.Word)/4)), b.m.ids, wordBuf, tblBuf, state)
	} else {
		b.add(embedNorm(maxTokens, uint32(len(e.Word)/4)), b.m.ids, wordBuf, tblBuf, state)
	}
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

func float32ToHalf(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	if exp == 0xff {
		if mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	exp -= 112
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		half := mant >> shift
		roundBit := uint32(1) << (shift - 1)
		rem := mant & ((roundBit << 1) - 1)
		if rem > roundBit || (rem == roundBit && (half&1) != 0) {
			half++
		}
		return sign | uint16(half)
	}
	if exp >= 31 {
		return sign | 0x7bff
	}
	half := (uint32(exp) << 10) | (mant >> 13)
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && (half&1) != 0) {
		half++
	}
	return sign | uint16(half)
}

// Pre-dequantize INT8 columns to FP16, padding column count to a multiple of 64.
func packColumnsFP16(dst []float32, w Matrix, k, nPadded int) {
	halves := unsafe.Slice((*uint16)(unsafe.Pointer(&dst[0])), len(dst)*2)
	clear(halves)
	for c, zp := range w.Zero {
		scale := w.Scale[c]
		for j, v := range w.Values[c*k:][:k] {
			halves[c*k+j] = float32ToHalf(float32(int32(v)-zp) * scale)
		}
	}
}

func (b *builder) projectFP16(x, out *buffer, w Matrix, k, n int, f32Out bool) {
	if b.err != nil {
		return
	}
	if len(w.Values) != k*n || len(w.Scale) != n || len(w.Zero) != n || len(w.Bias) != n {
		b.err = fmt.Errorf("Vulkan: invalid %dx%d projection", k, n)
		return
	}
	nPadded := ((n + 63) / 64) * 64
	weights, data := b.weight(k * nPadded / 2)
	if b.err != nil {
		return
	}
	packColumnsFP16(data, w, k, nPadded)
	if f32Out {
		b.add(cooperativeFP16Classifier(maxTokens, uint32(k), uint32(n)), x, weights, b.vector(w.Bias, n), out)
	} else {
		b.add(cooperativeFP16Linear(maxTokens, uint32(k), uint32(n)), x, weights, b.vector(w.Bias, n), out)
	}
}

func (b *builder) projectFP16Gelu(x, out *buffer, w Matrix, smooth []float32, k, n int) {
	if b.err != nil {
		return
	}
	if len(w.Values) != k*n || len(w.Scale) != n || len(w.Zero) != n || len(w.Bias) != n || len(smooth) != n {
		b.err = fmt.Errorf("Vulkan: invalid %dx%d fused GELU projection", k, n)
		return
	}
	nPadded := ((n + 63) / 64) * 64
	weights, data := b.weight(k * nPadded / 2)
	if b.err != nil {
		return
	}
	packColumnsFP16(data, w, k, nPadded)
	bsBuf, bs := b.weight(2 * n)
	if b.err != nil {
		return
	}
	for j := range n {
		bs[2*j], bs[2*j+1] = w.Bias[j], smooth[j]
	}
	b.add(cooperativeFP16GeluLinear(maxTokens, uint32(k), uint32(n)), x, weights, bsBuf, out)
}

func (b *builder) projectGeneric(x, out *buffer, w Matrix, k, n int) {
	if b.err != nil {
		return
	}
	if len(w.Values) != k*n || len(w.Scale) != n || len(w.Zero) != n || len(w.Bias) != n {
		b.err = fmt.Errorf("Vulkan: invalid %dx%d projection", k, n)
		return
	}
	weights, data := b.weight(k * n)
	if b.err != nil {
		return
	}
	for c, zp := range w.Zero {
		scale := w.Scale[c]
		col := data[c*k:][:k]
		for j, v := range w.Values[c*k:][:k] {
			col[j] = float32(int32(v)-zp) * scale
		}
	}
	b.add(genericTiledLinear(maxTokens, uint32(k), uint32(n)), x, weights, b.vector(w.Bias, n), out)
}

func (b *builder) projectGenericGelu(x, out *buffer, w Matrix, smooth []float32, k, n int) {
	if b.err != nil {
		return
	}
	if len(w.Values) != k*n || len(w.Scale) != n || len(w.Zero) != n || len(w.Bias) != n || len(smooth) != n {
		b.err = fmt.Errorf("Vulkan: invalid %dx%d fused GELU projection", k, n)
		return
	}
	weights, data := b.weight(k * n)
	if b.err != nil {
		return
	}
	for c, zp := range w.Zero {
		scale := w.Scale[c]
		col := data[c*k:][:k]
		for j, v := range w.Values[c*k:][:k] {
			col[j] = float32(int32(v)-zp) * scale
		}
	}
	bsBuf, bs := b.weight(2 * n)
	if b.err != nil {
		return
	}
	for j := range n {
		bs[2*j], bs[2*j+1] = w.Bias[j], smooth[j]
	}
	b.add(genericTiledGeluLinear(maxTokens, uint32(k), uint32(n)), x, weights, bsBuf, out)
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
	useFP16 := m.Cooperative.fitsFP16(hidden) && m.Cooperative.fitsFP16(intermediate) && len(w.Embedding.Word) != 0
	project := func(x, out *buffer, mat Matrix, k, n int) {
		if useFP16 {
			b.projectFP16(x, out, mat, k, n, false)
		} else {
			b.projectGeneric(x, out, mat, k, n)
		}
	}
	stateWords := maxTokens * hidden
	wideWords := maxTokens * intermediate
	if useFP16 {
		stateWords /= 2
		wideWords /= 2
	}
	if len(w.Embedding.Word) == 0 {
		m.input = b.alloc(maxTokens*hidden, transferSrc, mapped)
	}
	m.state = b.alloc(stateWords, storageUsage|transferDst, deviceLocal)
	m.output = b.alloc(maxTokens*classes, storageUsage, mapped)
	b.addEmbedding(w.Embedding, m.state, useFP16)
	// Both residual paths need their input until normalization. The wider
	// workspace holds QKV, then the up projection after attention has read V.
	wide := b.scratch(wideWords)
	ctx, projected := b.scratch(stateWords), b.scratch(stateWords)
	normOp := skipNorm(maxTokens)
	if useFP16 {
		normOp = skipNormSubgroupFP16(maxTokens)
	}
	for j := range w.Layers {
		l := &w.Layers[j]
		project(m.state, wide, l.QKV, hidden, 3*hidden)
		if useFP16 {
			b.add(flashAttentionCoop(maxTokens), wide, ctx)
		} else {
			b.add(flashAttention(maxTokens), wide, ctx)
		}
		project(ctx, projected, l.Attention, hidden, hidden)
		b.add(normOp, projected, m.state, b.vector(l.Gamma1, hidden), b.vector(l.Beta1, hidden))
		if useFP16 {
			b.projectFP16Gelu(projected, wide, l.Up, l.Smooth, hidden, intermediate)
		} else {
			b.projectGenericGelu(projected, wide, l.Up, l.Smooth, hidden, intermediate)
		}
		project(wide, m.state, l.Down, intermediate, hidden)
		b.add(normOp, m.state, projected, b.vector(l.Gamma2, hidden), b.vector(l.Beta2, hidden))
		if b.err != nil {
			return fmt.Errorf("Vulkan layer %d: %w", j, b.err)
		}
	}
	if useFP16 {
		b.projectFP16(m.state, m.output, w.Classifier, hidden, classes, true)
	} else {
		b.projectGeneric(m.state, m.output, w.Classifier, hidden, classes)
	}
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

// RunIDs evaluates embeddings, encoder and classifier directly on GPU for one unpadded window.
func (m *Model) RunIDs(ids []int) ([]float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.vk == nil {
		return nil, ErrClosed
	}
	if m.failure != nil {
		return nil, m.failure
	}
	n := len(ids)
	if n < 1 || n > maxTokens {
		return nil, fmt.Errorf("Vulkan: invalid window length %d", n)
	}
	if m.ids == nil {
		return nil, errors.New("Vulkan: GPU embeddings not configured")
	}
	dst := unsafe.Slice((*uint32)(unsafe.Pointer(&m.ids.data[0])), n)
	for i, id := range ids {
		if id < 0 || id >= m.vocab {
			return nil, fmt.Errorf("Vulkan: token id %d out of range [0,%d)", id, m.vocab)
		}
		dst[i] = uint32(id)
	}
	if err := m.record(n); err != nil {
		m.failure = err
		return nil, err
	}
	if err := m.cmd.run(); err != nil {
		m.failure = err
		return nil, err
	}
	return slices.Clone(m.output.data[:n*classes]), nil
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
	m.buffers, m.input, m.state, m.output, m.ids, m.vocab = nil, nil, nil, nil, nil, 0
	if m.d != nil {
		m.d.close()
		m.d = nil
	}
}
