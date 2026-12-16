//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	_ "embed"
	"fmt"
)

// The encoder uses packed Q, K and V per token, with contiguous channels
// per head. Only live rows participate in attention, never padded rows.
const (
	maxTokens = 512
	heads     = 12
	headWidth = 32
	hidden    = heads * headWidth
)

//go:embed shader/matmul.spv
var matmulShader []byte

//go:embed shader/attention.spv
var attentionShader []byte

//go:embed shader/softmax.spv
var softmaxShader []byte

//go:embed shader/context.spv
var contextShader []byte

//go:embed shader/layernorm.spv
var layerNormShader []byte

//go:embed shader/gelu.spv
var geluShader []byte

// An operator describes one dispatch. bind validates the live range of
// every binding and gives the caller a pipeline to close after use.
type operator struct {
	code    []byte
	dims    dimensions
	x, y, z uint32
	sizes   []uint32
}

func (op operator) bind(d *device, buffers ...*buffer) (grid, error) {
	if op.dims.rows == 0 || op.dims.rows > maxTokens || op.dims.inner > 4*hidden || op.dims.cols > 4*hidden || len(buffers) != len(op.sizes) {
		return grid{}, fmt.Errorf("invalid compute shape %+v with %d bindings", op.dims, len(buffers))
	}
	for i, size := range op.sizes {
		if size == 0 || len(buffers[i].data) < int(size) {
			return grid{}, fmt.Errorf("binding %d has %d elements, need %d", i, len(buffers[i].data), size)
		}
	}
	p, err := d.newPipeline(op.code, buffers...)
	if err != nil {
		return grid{}, err
	}
	return grid{pipeline: p, x: op.x, y: op.y, z: op.z, dims: op.dims}, nil
}

// linear takes row-major activations, column-major weights, bias and output.
func linear(rows, inner, cols uint32) operator {
	return operator{matmulShader, dimensions{rows, inner, cols}, (cols + 15) / 16, (rows + 15) / 16, 1,
		[]uint32{rows * inner, cols * inner, cols, rows * cols}}
}

func attention(rows uint32) operator {
	return operator{attentionShader, dimensions{rows: rows}, (rows + 15) / 16, (rows + 7) / 8, heads,
		[]uint32{rows * 3 * hidden, heads * rows * rows}}
}

// softmax overwrites the attention scores, one workgroup per query per head.
func softmax(rows uint32) operator {
	return operator{softmaxShader, dimensions{rows: rows}, rows, heads, 1, []uint32{heads * rows * rows}}
}

func contextMix(rows uint32) operator {
	return operator{contextShader, dimensions{rows: rows}, (rows + 3) / 4, heads, 1,
		[]uint32{heads * rows * rows, rows * 3 * hidden, rows * hidden}}
}

// Both post-projection operators update the linear output in place. The
// projection already added bias; the residual and affine weights are separate.
func skipNorm(rows uint32) operator {
	return operator{layerNormShader, dimensions{rows: rows}, rows, 1, 1,
		[]uint32{rows * hidden, rows * hidden, hidden, hidden}}
}

func gelu(rows, cols uint32) operator {
	return operator{geluShader, dimensions{rows: rows, cols: cols}, (cols + 127) / 128, rows, 1,
		[]uint32{rows * cols, cols}}
}
