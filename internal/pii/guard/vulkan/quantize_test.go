//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"math"
	"testing"
)

func TestShaderRange(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		const n = 129 * 384
		x := samples(n, 17)
		want := make([]float64, 256)
		for i, v := range x {
			g := i / 128 % 128
			want[2*g] = min(want[2*g], float64(v))
			want[2*g+1] = max(want[2*g+1], float64(v))
		}
		checkOperator(t, d, activationRange(129, 384), 1, want, 0, 0, x, nil)
	})
}

func TestShaderQuantize(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		for _, x := range [][]float32{{0, 0, 0}, {-100, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 155}, {0, 0.25, 1, 2}, {-3, -2, -1}} {
			ranges := make([]float32, 256)
			for _, v := range x {
				ranges[4] = min(ranges[4], v)
				ranges[201] = max(ranges[201], v)
			}
			scale := (ranges[201] - ranges[4]) / 255
			if scale == 0 {
				scale = 1
			}
			zp := math.RoundToEven(float64(-ranges[4] / scale))
			want := make([]float64, len(x)+1)
			for j, v := range x {
				want[j] = min(255-zp, max(-zp, math.RoundToEven(float64(v/scale))))
			}
			want[len(x)] = float64(scale)
			checkOperator(t, d, quantize(1, uint32(len(x))), 2, want, 1e-8, 0, x, ranges, nil)
		}
	})
}

func TestShaderQuantizedLinear(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		const rows, k, n = 17, 1536, 21
		x, w, bias := make([]float32, rows*k+1), make([]float32, k*n+n), samples(n, 42)
		for i := range rows * k {
			x[i] = float32((i*17)%256 - 112)
		}
		for i := range k * n {
			w[i] = float32((i*23)%251 - 128)
		}
		x[rows*k] = .007
		for j := range n {
			w[k*n+j] = float32(j+1) * .0001
		}
		want := make([]float64, rows*n)
		for i := range rows {
			for j := range n {
				var sum int32
				for c := range k {
					sum += int32(x[i*k+c]) * int32(w[j*k+c])
				}
				want[i*n+j] = float64(float32(sum)*(x[rows*k]*w[k*n+j]) + bias[j])
			}
		}
		checkOperator(t, d, quantizedLinear(rows, k, n), 3, want, 1e-6, 1e-6, x, w, bias, nil)
	})
}
