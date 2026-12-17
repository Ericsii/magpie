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

//go:embed shader/range.spv
var rangeShader []byte

//go:embed shader/quantize.spv
var quantizeShader []byte

//go:embed shader/quantize_packed.spv
var packedQuantizeShader []byte

//go:embed shader/matmul_coop.spv
var cooperativeShader []byte

//go:embed shader/quantized.spv
var quantizedShader []byte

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
	code  []byte
	dims  dimensions
	shape dispatchShape
	sizes []uint32
}

func (op operator) bind(d *device, buffers ...*buffer) (grid, error) {
	return op.bindShared(d, nil, buffers...)
}

func (op operator) bindShared(d *device, shared *pipeline, buffers ...*buffer) (grid, error) {
	if op.dims.rows == 0 || op.dims.rows > maxTokens || op.dims.inner > 4*hidden || op.dims.cols > 4*hidden || len(buffers) != len(op.sizes) {
		return grid{}, fmt.Errorf("invalid compute shape %+v with %d bindings", op.dims, len(buffers))
	}
	for i, size := range op.sizes {
		if size == 0 || buffers[i].elements < int(size) {
			return grid{}, fmt.Errorf("binding %d has %d elements, need %d", i, buffers[i].elements, size)
		}
	}
	if op.shape == cooperativeGrid && !d.tile.fits(op.dims.inner, op.dims.cols) {
		return grid{}, fmt.Errorf("unsupported cooperative matrix projection %+v", op.dims)
	}
	p, err := d.bindPipeline(shared, op.code, op.shape == cooperativeGrid, buffers...)
	if err != nil {
		return grid{}, err
	}
	return op.grid(p), nil
}

func (op operator) grid(p *pipeline) grid {
	g := grid{pipeline: p, shape: op.shape, dims: op.dims}
	g.resize(op.dims.rows)
	return g
}

type dispatchShape uint8

const (
	linearGrid dispatchShape = iota
	cooperativeGrid
	attentionGrid
	softmaxGrid
	contextGrid
	normGrid
	geluGrid
	reductionGrid
)

func (g *grid) resize(rows uint32) {
	g.dims.rows = rows
	switch g.shape {
	case reductionGrid:
		g.x, g.y, g.z = 128, 1, 1
	case cooperativeGrid:
		tile := g.pipeline.device.tile
		g.x, g.y, g.z = g.dims.cols/(2*tile.N), (rows+tile.M-1)/tile.M, 1
	case linearGrid:
		g.x, g.y, g.z = (g.dims.cols+15)/16, (rows+15)/16, 1
	case attentionGrid:
		g.x, g.y, g.z = (rows+15)/16, (rows+7)/8, heads
	case softmaxGrid:
		g.x, g.y, g.z = rows, heads, 1
	case contextGrid:
		g.x, g.y, g.z = (rows+3)/4, heads, 1
	case normGrid:
		g.x, g.y, g.z = rows, 1, 1
	case geluGrid:
		g.x, g.y, g.z = (g.dims.cols+127)/128, rows, 1
	}
}

// linear takes row-major activations, column-major weights, bias and output.
func linear(rows, inner, cols uint32) operator {
	return operator{matmulShader, dimensions{rows, inner, cols}, linearGrid,
		[]uint32{rows * inner, cols * inner, cols, rows * cols}}
}

func activationRange(rows, inner uint32) operator {
	return operator{rangeShader, dimensions{rows: rows, inner: inner}, reductionGrid, []uint32{rows * inner, 256}}
}

func quantize(rows, inner uint32) operator {
	return operator{quantizeShader, dimensions{rows: rows, inner: inner}, reductionGrid, []uint32{rows * inner, 256, rows*inner + 1}}
}

func (tile MatrixTile) fits(inner, cols uint32) bool {
	return tile.M != 0 && tile.N != 0 && tile.K != 0 && inner%tile.K == 0 && inner%2 == 0 && cols%(2*tile.N) == 0
}

// Sizes are in 32-bit buffer words, including the aligned scale header.
func packedSize(rows, inner, m uint32) uint32 {
	return 4 + ((rows+m-1)/m)*m*inner/2
}

func packedQuantize(rows, inner, m uint32) operator {
	return operator{packedQuantizeShader, dimensions{rows, inner, m}, reductionGrid,
		[]uint32{rows * inner, 256, packedSize(rows, inner, m)}}
}

func cooperativeLinear(rows, inner, cols uint32, tile MatrixTile) operator {
	return operator{cooperativeShader, dimensions{rows, inner, cols}, cooperativeGrid,
		[]uint32{packedSize(rows, inner, tile.M), cols * inner / 2, 2 * cols, rows * cols}}
}

func quantizedLinear(rows, inner, cols uint32) operator {
	return operator{quantizedShader, dimensions{rows, inner, cols}, linearGrid,
		[]uint32{rows*inner + 1, cols*inner + cols, cols, rows * cols}}
}

func attention(rows uint32) operator {
	return operator{attentionShader, dimensions{rows: rows}, attentionGrid,
		[]uint32{rows * 3 * hidden, heads * rows * rows}}
}

// softmax overwrites the attention scores, one workgroup per query per head.
func softmax(rows uint32) operator {
	return operator{softmaxShader, dimensions{rows: rows}, softmaxGrid, []uint32{heads * rows * rows}}
}

func contextMix(rows uint32) operator {
	return operator{contextShader, dimensions{rows: rows}, contextGrid,
		[]uint32{heads * rows * rows, rows * 3 * hidden, rows * hidden}}
}

// Both post-projection operators update the linear output in place. The
// projection already added bias; the residual and affine weights are separate.
func skipNorm(rows uint32) operator {
	return operator{layerNormShader, dimensions{rows: rows}, normGrid,
		[]uint32{rows * hidden, rows * hidden, hidden, hidden}}
}

func gelu(rows, cols uint32) operator {
	return operator{geluShader, dimensions{rows: rows, cols: cols}, geluGrid,
		[]uint32{rows * cols, cols}}
}
