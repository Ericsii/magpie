//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// Give every binding a distinct deterministic sequence, including negative
// values. Reference outputs are calculated before the GPU modifies inputs.
func samples(n int, seed uint64) []float32 {
	r := rand.New(rand.NewPCG(seed, 23))
	x := make([]float32, n)
	for i := range x {
		x[i] = 2*r.Float32() - 1
	}
	return x
}

func checkOperator(t *testing.T, d *device, op operator, output int, want []float64, atol, rtol float64, inputs ...[]float32) {
	t.Helper()
	buffers := make([]*buffer, len(inputs))
	for i, src := range inputs {
		size := int(op.sizes[i])
		if src != nil && len(src) != size {
			t.Fatalf("binding %d: input length %d, want %d", i, len(src), size)
		}
		b, err := d.newBuffer(size, storageUsage, mapped)
		if err != nil {
			t.Fatal(err)
		}
		defer b.close()
		buffers[i] = b
		if src == nil {
			for j := range b.data {
				b.data[j] = float32(math.NaN())
			}
		} else {
			copy(b.data, src)
		}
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
	got := buffers[output].data
	if len(got) != len(want) {
		t.Fatalf("got %d elements, want %d", len(got), len(want))
	}
	var worst float64
	for j, ref := range want {
		diff := math.Abs(float64(got[j]) - ref)
		limit := atol + rtol*math.Abs(ref)
		if !(diff <= limit) {
			t.Fatalf("element %d: GPU %.9g, reference %.9g, error %.3g exceeds %.3g", j, got[j], ref, diff, limit)
		}
		worst = max(worst, diff)
	}
	t.Logf("%d elements, max abs error %.3g", len(got), worst)
}

func TestShaderLayerNorm(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		const rows = 17
		x, skip := samples(rows*hidden, 4), samples(rows*hidden, 5)
		gamma, beta := samples(hidden, 6), samples(hidden, 7)
		for j := range hidden {
			x[j], skip[j] = 0.17, 0.25
			x[hidden+j] *= 1e-6
			skip[hidden+j] *= 1e-6
		}
		want := make([]float64, len(x))
		for r := range rows {
			row := want[r*hidden:][:hidden]
			var mean, variance float64
			for j := range row {
				i := r*hidden + j
				row[j] = float64(x[i] + skip[i])
				mean += row[j]
			}
			mean /= hidden
			for j := range row {
				row[j] -= mean
				variance += row[j] * row[j]
			}
			inv := 1 / math.Sqrt(variance/hidden+1e-12)
			for j := range row {
				row[j] = row[j]*inv*float64(gamma[j]) + float64(beta[j])
			}
		}
		checkOperator(t, d, skipNorm(rows), 0, want, 2e-6, 1e-6, x, skip, gamma, beta)
	})
}

func TestShaderGELU(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		for _, cols := range []int{129, 1536} {
			t.Run(fmt.Sprint(cols), func(t *testing.T) {
				const rows = 17
				x, smooth := samples(rows*cols, 12), samples(cols, 13)
				for j := range x {
					x[j] *= 8
				}
				copy(x, []float32{-40, -5, -1, -1e-6, 0, 1e-6, 1, 5, 40})
				want := make([]float64, len(x))
				for j, v := range x {
					z := float64(v)
					want[j] = 0.5 * z * (1 + math.Erf(z/math.Sqrt2)) * float64(smooth[j%cols])
				}
				checkOperator(t, d, gelu(rows, uint32(cols)), 0, want, 1e-6, 5e-7, x, smooth)
			})
		}
	})
}

func TestShaderMatMul(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		// Tails in all three axes, then the actual encoder and classifier widths.
		for _, shape := range [][3]int{{17, 31, 19}, {16, 384, 1152}, {17, 384, 384}, {16, 384, 1536}, {17, 1536, 384}, {33, 384, 21}} {
			m, k, n := shape[0], shape[1], shape[2]
			t.Run(fmt.Sprintf("%dx%dx%d", m, k, n), func(t *testing.T) {
				x, w, bias := samples(m*k, 1), samples(n*k, 2), samples(n, 3)
				want := make([]float64, m*n)
				for row := range m {
					for col := range n {
						sum := float64(bias[col])
						for j := range k {
							sum += float64(x[row*k+j]) * float64(w[col*k+j])
						}
						want[row*n+col] = sum
					}
				}
				checkOperator(t, d, linear(uint32(m), uint32(k), uint32(n)), 3, want, 4e-5, 4e-6, x, w, bias, nil)
			})
		}
	})
}
