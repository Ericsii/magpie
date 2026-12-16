//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"math"
	"strconv"
	"testing"
)

func TestShaderAttention(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		for _, n := range []int{1, 19, 512} {
			t.Run(strconv.Itoa(n), func(t *testing.T) {
				qkv := samples(n*3*hidden, 42)
				want := make([]float64, heads*n*n)
				for h := range heads {
					for q := range n {
						query := qkv[q*3*hidden+h*headWidth:][:headWidth]
						for k := range n {
							key := qkv[k*3*hidden+hidden+h*headWidth:][:headWidth]
							var score float64
							for i, x := range query {
								score += float64(x) * float64(key[i])
							}
							want[(h*n+q)*n+k] = score / math.Sqrt(headWidth)
						}
					}
				}
				checkOperator(t, d, attention(uint32(n)), 1, want, 1e-6, 1e-6, qkv, nil)
			})
		}
	})
}

func TestShaderSoftmax(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		for _, n := range []int{1, 17, 129, 511, 512} {
			t.Run(strconv.Itoa(n), func(t *testing.T) {
				x := samples(heads*n*n, 30)
				want := make([]float64, len(x))
				for r := range heads * n {
					row := x[r*n:][:n]
					for j := range row {
						switch r % 4 {
						case 0:
							row[j] = -10000 // every probability must be 1/n
						case 1:
							row[j] = row[j]*10 + 10000 // exp would overflow before subtracting max
						case 2:
							row[j] *= 500 // underflow in the tail
						}
					}
					mx := row[0]
					for _, v := range row {
						mx = max(mx, v)
					}
					var sum float64
					for j, v := range row {
						e := math.Exp(float64(v) - float64(mx))
						want[r*n+j] = e
						sum += e
					}
					for j := range row {
						want[r*n+j] /= sum
					}
				}
				checkOperator(t, d, softmax(uint32(n)), 0, want, 2e-7, 2e-6, x)
			})
		}
	})
}

func TestShaderContext(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		for _, n := range []int{1, 19, 512} {
			t.Run(strconv.Itoa(n), func(t *testing.T) {
				qkv := samples(n*3*hidden, 8)
				weights := samples(heads*n*n, 9)
				want := make([]float64, n*hidden)
				for h := range heads {
					for q := range n {
						row := weights[(h*n+q)*n:][:n]
						var sum float32
						for j := range row {
							row[j] += 1
							sum += row[j]
						}
						for k := range row {
							row[k] /= sum
							values := qkv[k*3*hidden+2*hidden+h*headWidth:][:headWidth]
							for c, v := range values {
								want[q*hidden+h*headWidth+c] += float64(row[k]) * float64(v)
							}
						}
					}
				}
				checkOperator(t, d, contextMix(uint32(n)), 2, want, 1e-6, 1e-6, weights, qkv, nil)
			})
		}
	})
}
