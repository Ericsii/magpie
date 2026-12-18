//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"errors"
	"math"
	"runtime"
	"slices"
	"testing"
	"time"
	"unsafe"
)

func TestCooperativeLayouts(t *testing.T) {
	for _, f := range []struct {
		name      string
		got, want uintptr
	}{
		{"VkApplicationInfo", unsafe.Sizeof(applicationInfo{}), 48},
		{"VkExtensionProperties", unsafe.Sizeof(extensionProperty{}), 260},
		{"VkPhysicalDeviceFeatures2", unsafe.Sizeof(features2{}), 240},
		{"VkPhysicalDeviceProperties2", unsafe.Sizeof(properties2{}), 840},
		{"VkPhysicalDeviceCooperativeMatrixFeaturesKHR", unsafe.Sizeof(matrixFeatures{}), 24},
		{"VkPhysicalDeviceVulkanMemoryModelFeatures", unsafe.Sizeof(memoryModelFeatures{}), 32},
		{"VkPhysicalDeviceShaderFloat16Int8Features", unsafe.Sizeof(float16Features{}), 24},
		{"VkPhysicalDevice16BitStorageFeatures", unsafe.Sizeof(storage16Features{}), 32},
		{"VkPhysicalDeviceSubgroupSizeControlFeatures", unsafe.Sizeof(subgroupFeatures{}), 24},
		{"VkPhysicalDeviceSubgroupProperties", unsafe.Sizeof(subgroupProperties{}), 32},
		{"VkPhysicalDeviceCooperativeMatrixPropertiesKHR", unsafe.Sizeof(matrixStages{}), 24},
		{"VkCooperativeMatrixPropertiesKHR", unsafe.Sizeof(matrixProperty{}), 56},
		{"scope", unsafe.Offsetof(matrixProperty{}.scope), 48},
		{"VkSpecializationInfo", unsafe.Sizeof(specializationInfo{}), 32},
		{"VkSpecializationMapEntry", unsafe.Sizeof(specializationEntry{}), 16},
	} {
		if f.got != f.want {
			t.Errorf("%s: got %d want %d", f.name, f.got, f.want)
		}
	}
}

func TestCooperativeFeatures(t *testing.T) {
	var exts [2]extensionProperty
	copy(exts[0].name[:], matrixExtension)
	copy(exts[1].name[:], subgroupExtension)
	if matrixExtensions(api12, exts[:1]) || !matrixExtensions(api12, exts[:]) || !matrixExtensions(api13, exts[:1]) || matrixExtensions(api13, exts[1:]) || matrixExtensions(api12-1, exts[:]) {
		t.Fatal("incorrect full-subgroup extension requirements")
	}
	var pins runtime.Pinner
	defer pins.Unpin()
	for _, api := range []uint32{api12, api13} {
		var ci deviceCreateInfo
		ci.enableCooperative(&pins, api)
		f := ci.next
		if !f.supported() || ci.extensionCount != map[uint32]uint32{api12: 2, api13: 1}[api] {
			t.Fatalf("incomplete feature request: %+v", ci)
		}
		for _, flag := range []*uint32{&f.matrix, &f.next.model, &f.next.next.float16, &f.next.next.next.storage, &f.next.next.next.next.full} {
			*flag = 0
			if f.supported() {
				t.Fatal("accepted incomplete FP16 cooperative features")
			}
			*flag = 1
		}
	}
}

func TestCooperativeSelection(t *testing.T) {
	base := matrixProperty{m: 16, n: 8, k: 16, c: 1, result: 1, scope: 3}
	for _, bad := range []func(*matrixProperty){
		func(p *matrixProperty) { p.k = 7 }, func(p *matrixProperty) { p.n = 0 }, func(p *matrixProperty) { p.m = 3 }, func(p *matrixProperty) { p.saturating = 1 }, func(p *matrixProperty) { p.scope = 2 }, func(p *matrixProperty) { p.result = 0 }, func(p *matrixProperty) { p.c = 0 }, func(p *matrixProperty) { p.a = 3 }, func(p *matrixProperty) { p.b = 1 },
	} {
		p := base
		bad(&p)
		if chooseTile(32, []matrixProperty{p}).M != 0 {
			t.Fatalf("selected incompatible tile %+v", p)
		}
	}
	for _, size := range []uint32{0, 17, 256} {
		if chooseTile(size, []matrixProperty{base}).M != 0 {
			t.Fatalf("accepted subgroup %d", size)
		}
	}
	for _, size := range []uint32{16, 32, 64} {
		tile := chooseTile(size, []matrixProperty{base})
		if tile != (MatrixTile{16, 8, 16, size}) || tile.fits(hidden, classes) || !tile.fits(intermediate, hidden) {
			t.Fatalf("bad projection selection %+v", tile)
		}
		p := &pipeline{device: &device{tile: tile}}
		g := cooperativeLinear(maxTokens, hidden, intermediate, tile).grid(p)
		for _, n := range []uint32{1, 16, 17, 511, 512} {
			g.resize(n)
			if g.x != 96 || g.y != (n+15)/16 || g.z != 1 || packedSize(n, hidden, tile.M) != 4+g.y*16*hidden/2 {
				t.Fatalf("rows %d: %+v", n, g)
			}
		}
	}
}

func TestCooperativeRetry(t *testing.T) {
	tile := MatrixTile{16, 16, 16, 32}
	generic := MatrixTile{}
	bad := errors.New("probe rejected")
	lost := resultError("vkQueueSubmit", -4)
	for _, tc := range []struct {
		first                  MatrixTile
		fastErr, coreErr, want error
		order                  []MatrixTile
	}{
		{generic, nil, nil, nil, []MatrixTile{generic}},
		{tile, nil, nil, nil, []MatrixTile{tile}},
		{tile, bad, nil, nil, []MatrixTile{tile, generic}},
		{tile, bad, bad, bad, []MatrixTile{tile, generic}},
		{tile, lost, nil, lost, []MatrixTile{tile}},
	} {
		var order []MatrixTile
		err := tryProjection(tc.first, func(mode MatrixTile) error {
			order = append(order, mode)
			if mode.M == 0 {
				return tc.coreErr
			}
			return tc.fastErr
		})
		if err != tc.want || !slices.Equal(order, tc.order) {
			t.Fatalf("attempts %v: %v; want %v: %v", order, err, tc.order, tc.want)
		}
	}
	ok, err := selectGPU([]Device{{Type: discreteGPU}, {Type: integratedGPU}}, func(i int) error {
		if i != 0 {
			t.Fatal("retried another device after failed accuracy check")
		}
		return rejectedDevice{bad}
	})
	if ok || err != bad {
		t.Fatalf("rejection: %t %v", ok, err)
	}
}

func TestCooperativePacking(t *testing.T) {
	w := Matrix{Values: make([]int8, 512), Zero: []int32{-128, 127}}
	for j := range w.Values {
		w.Values[j] = int8(j%256 - 128)
	}
	buf := make([]float32, 256)
	packColumns(buf, w, 256)
	for j, h := range unsafe.Slice((*uint16)(unsafe.Pointer(&buf[0])), 512) {
		want := int32(w.Values[j]) - w.Zero[j/256]
		if h == 0 && want == 0 {
			continue
		}
		got := math.Ldexp(float64(1024+h%1024), int(h>>10&31)-25)
		if h>>15 != 0 {
			got = -got
		}
		if got != float64(want) {
			t.Fatalf("column packing at %d: %g, want %d", j, got, want)
		}
	}
}

func TestShaderPackedQuantize(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		const rows, k, m = 17, 384, 16
		op := packedQuantize(rows, k, m)
		var buffers []*buffer
		for _, size := range op.sizes {
			b, err := d.newBuffer(int(size), storageUsage, mapped)
			if err != nil {
				t.Fatal(err)
			}
			defer b.close()
			buffers = append(buffers, b)
			clear(b.data)
		}
		x, r, out := buffers[0].data, buffers[1].data, buffers[2].data
		r[0], r[255] = -200, 55
		values := [...]float32{-200, 55, 2.5, 3.5, -1.5, 1}
		for j := range x {
			x[j] = values[j%len(values)]
		}
		for j := range out {
			out[j] = -1
		}
		g, err := op.bind(d, buffers...)
		if err != nil {
			t.Fatal(err)
		}
		defer g.pipeline.close()
		cmd, err := d.newCommand(g)
		if err != nil {
			t.Fatal(err)
		}
		defer cmd.close()
		if err := cmd.run(); err != nil {
			t.Fatal(err)
		}
		if out[0] != 1 {
			t.Fatalf("activation scale %g", out[0])
		}
		bits := [...]uint16{0xda40, 0x52e0, 0x4000, 0x4400, 0xc000, 0x3c00}
		for j, h := range unsafe.Slice((*uint16)(unsafe.Pointer(&out[4])), 2*(len(out)-4)) {
			var want uint16
			if j < len(x) {
				want = bits[j%len(bits)]
			}
			if h != want {
				t.Fatalf("element %d: %#x, want %#x", j, h, want)
			}
		}
	})
}

// Compare real, separately recorded projection commands on the same device.
// Include the range reduction, quantization and epilogue, exclude upload.
func TestShaderCooperativeMatMul(t *testing.T) {
	withGPU(t, true, func(t *testing.T, d *device) {
		for _, shape := range [][3]int{{17, hidden, 3 * hidden}, {31, hidden, hidden}, {128, hidden, intermediate}, {511, intermediate, hidden}, {512, hidden, hidden}} {
			compareProjection(t, d, shape[0], shape[1], shape[2])
		}
	})
}

func compareProjection(t *testing.T, d *device, rows, k, n int) {
	t.Helper()
	w := Matrix{Values: make([]int8, k*n), Zero: make([]int32, n), Scale: make([]float32, n), Bias: samples(n, 34)}
	for j := range w.Values {
		w.Values[j] = int8((j*17+j/k)%37 - 18)
	}
	for j := range n {
		w.Zero[j] = int32(j%5) - 2
		w.Scale[j] = float32(1+j%7) / 256
	}
	x := samples(rows*k, 14)
	var commands [2]*command
	var outputs [2][]float32
	for i, tile := range []MatrixTile{{}, d.tile} {
		m := &Model{d: d, Cooperative: tile}
		defer func() { m.d = nil; m.releaseDevice() }()
		stage, err := d.newBuffer(k*n+n, transferSrc, mapped)
		if err != nil {
			t.Fatal(err)
		}
		b := builder{m: m, shared: make(map[*byte]*pipeline), staging: stage}
		b.ranges = b.scratch(256)
		b.quantized = b.scratch(maxTokens*k + 1)
		input := b.alloc(maxTokens*k, transferSrc, mapped)
		local := b.alloc(maxTokens*k, storageUsage|transferDst, deviceLocal)
		out := b.alloc(maxTokens*n, storageUsage, mapped)
		b.project(local, out, w, k, n)
		b.flush()
		stage.close()
		if b.err != nil {
			t.Fatal(b.err)
		}
		if (m.steps[2].shape == cooperativeGrid || m.steps[2].shape == cooperativeTiledGrid) != (i == 1) {
			t.Fatal("projection silently changed mode")
		}
		copy(input.data, x)
		outputs[i] = out.data[:rows*n]
		for j := range outputs[i] {
			outputs[i][j] = float32(math.NaN())
		}
		for j := range m.steps {
			m.steps[j].resize(uint32(rows))
		}
		m.cmd, err = d.computeCommand(input, local, m.steps)
		if err != nil {
			t.Fatal(err)
		}
		commands[i] = m.cmd
		if err := m.cmd.run(); err != nil {
			t.Fatal(err)
		}
	}
	// Check boundary rows against a CPU dot product as well, so an identical
	// input-copy or scaling bug in both GPU paths cannot give a false pass.
	lo, hi := float32(0), float32(0)
	for _, v := range x {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	scale := (hi - lo) / 255
	zp := int(math.RoundToEven(float64(-lo / scale)))
	for _, r := range []int{0, rows - 1} {
		for _, c := range []int{0, n / 2, n - 1} {
			sum := 0
			for j := range k {
				q := int(math.RoundToEven(float64(x[r*k+j] / scale)))
				sum += min(255-zp, max(-zp, q)) * int(int32(w.Values[c*k+j])-w.Zero[c])
			}
			want := float32(sum)*(scale*w.Scale[c]) + w.Bias[c]
			got := outputs[1][r*n+c]
			if !(math.Abs(float64(got-want)) <= 1e-5*(1+math.Abs(float64(want)))) {
				t.Fatalf("row %d, col %d: GPU %g, CPU %g", r, c, got, want)
			}
		}
	}
	for j, ref := range outputs[0] {
		got := outputs[1][j]
		if !(math.Abs(float64(got-ref)) <= 1e-5*(1+math.Abs(float64(ref)))) {
			t.Fatalf("%dx%dx%d[%d]: cooperative %g, generic %g", rows, k, n, j, got, ref)
		}
	}
	var times [2][7]time.Duration
	for j := range times[0] {
		for s := range commands {
			i := s ^ (j & 1)
			start := time.Now()
			if err := commands[i].run(); err != nil {
				t.Fatal(err)
			}
			times[i][j] = time.Since(start)
		}
	}
	for i := range times {
		slices.Sort(times[i][:])
	}
	t.Logf("%dx%dx%d tile %+v, median including input copy and submit: generic %v, cooperative %v", rows, k, n, d.tile, times[0][3], times[1][3])
}
