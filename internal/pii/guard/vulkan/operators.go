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

//go:embed shader/matmul_generic_64.spv
var matmulGenericTiledShader []byte

//go:embed shader/matmul_generic_64_gelu.spv
var matmulGenericGeluShader []byte

//go:embed shader/range.spv
var rangeShader []byte

//go:embed shader/quantize.spv
var quantizeShader []byte

//go:embed shader/quantize_packed.spv
var packedQuantizeShader []byte

//go:embed shader/matmul_coop.spv
var cooperativeShader []byte

//go:embed shader/matmul_coop_64.spv
var cooperativeTiledShader []byte

//go:embed shader/matmul_fp16_64.spv
var cooperativeFP16Shader []byte

//go:embed shader/matmul_fp16_64_gelu.spv
var cooperativeFP16GeluShader []byte

//go:embed shader/matmul_fp16_32x64.spv
var cooperativeFP16NarrowShader []byte

//go:embed shader/matmul_fp16_32x64_f32out.spv
var cooperativeFP16ClassifierShader []byte

//go:embed shader/quantized.spv
var quantizedShader []byte

//go:embed shader/attention.spv
var attentionShader []byte

//go:embed shader/softmax.spv
var softmaxShader []byte

//go:embed shader/context.spv
var contextShader []byte

//go:embed shader/flash_attention.spv
var flashAttentionShader []byte

//go:embed shader/flash_attention_coop.spv
var flashAttentionCoopShader []byte

//go:embed shader/layernorm.spv
var layerNormShader []byte

//go:embed shader/layernorm_sg.spv
var layerNormSubgroupShader []byte

//go:embed shader/layernorm_sg_fp16.spv
var layerNormSubgroupFP16Shader []byte

//go:embed shader/gelu.spv
var geluShader []byte

//go:embed shader/embed.spv
var embedShader []byte

//go:embed shader/embed_fp16.spv
var embedFP16Shader []byte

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
	if (op.shape == cooperativeGrid || op.shape == cooperativeTiledGrid) && !d.tile.fits(op.dims.inner, op.dims.cols) {
		return grid{}, fmt.Errorf("unsupported cooperative matrix projection %+v", op.dims)
	}
	if (op.shape == cooperativeFP16Grid || op.shape == cooperativeFP16NarrowGrid) && !d.tile.fitsFP16(op.dims.inner) {
		return grid{}, fmt.Errorf("unsupported cooperative FP16 projection %+v", op.dims)
	}
	requireFullSubgroups := op.shape == cooperativeGrid || op.shape == cooperativeTiledGrid ||
		op.shape == cooperativeFP16Grid || op.shape == cooperativeFP16NarrowGrid ||
		op.shape == flashAttentionCoopGrid || op.shape == normSubgroupGrid
	p, err := d.bindPipeline(shared, op.code, requireFullSubgroups, buffers...)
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
	genericTiledGrid
	cooperativeGrid
	cooperativeTiledGrid
	cooperativeFP16Grid
	cooperativeFP16NarrowGrid
	attentionGrid
	softmaxGrid
	contextGrid
	flashAttentionGrid
	flashAttentionCoopGrid
	normGrid
	normSubgroupGrid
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
	case cooperativeTiledGrid:
		g.x, g.y, g.z = g.dims.cols/64, (rows+63)/64, 1
	case cooperativeFP16Grid:
		g.x, g.y, g.z = (g.dims.cols+63)/64, (rows+63)/64, 1
	case cooperativeFP16NarrowGrid:
		g.x, g.y, g.z = (g.dims.cols+63)/64, (rows+31)/32, 1
	case linearGrid:
		g.x, g.y, g.z = (g.dims.cols+15)/16, (rows+15)/16, 1
	case genericTiledGrid:
		g.x, g.y, g.z = (g.dims.cols+63)/64, (rows+63)/64, 1
	case attentionGrid:
		g.x, g.y, g.z = (rows+15)/16, (rows+7)/8, heads
	case softmaxGrid:
		g.x, g.y, g.z = rows, heads, 1
	case contextGrid:
		g.x, g.y, g.z = (rows+3)/4, heads, 1
	case flashAttentionGrid:
		g.x, g.y, g.z = (rows+15)/16, heads, 1
	case flashAttentionCoopGrid:
		g.x, g.y, g.z = (rows+31)/32, heads, 1
	case normGrid, normSubgroupGrid:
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

func genericTiledLinear(rows, inner, cols uint32) operator {
	return operator{matmulGenericTiledShader, dimensions{rows, inner, cols}, genericTiledGrid,
		[]uint32{rows * inner, cols * inner, cols, rows * cols}}
}

func genericTiledGeluLinear(rows, inner, cols uint32) operator {
	return operator{matmulGenericGeluShader, dimensions{rows, inner, cols}, genericTiledGrid,
		[]uint32{rows * inner, cols * inner, 2 * cols, rows * cols}}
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

func (tile MatrixTile) fitsTiled(inner, cols uint32) bool {
	return tile.M == 16 && tile.N == 16 && tile.K == 16 && tile.Subgroup == 32 && inner%32 == 0 && cols%64 == 0
}

func (tile MatrixTile) fitsFP16(inner uint32) bool {
	return tile.M == 16 && tile.N == 16 && tile.K == 16 && tile.Subgroup == 32 && inner%32 == 0
}

func cooperativeFP16Linear(rows, inner, cols uint32) operator {
	colsPadded := ((cols + 63) / 64) * 64
	if cols <= hidden {
		return operator{cooperativeFP16NarrowShader, dimensions{rows, inner, cols}, cooperativeFP16NarrowGrid,
			[]uint32{rows * inner / 2, colsPadded * inner / 2, cols, rows * cols / 2}}
	}
	return operator{cooperativeFP16Shader, dimensions{rows, inner, cols}, cooperativeFP16Grid,
		[]uint32{rows * inner / 2, colsPadded * inner / 2, cols, rows * cols / 2}}
}

func cooperativeFP16Classifier(rows, inner, cols uint32) operator {
	colsPadded := ((cols + 63) / 64) * 64
	return operator{cooperativeFP16ClassifierShader, dimensions{rows, inner, cols}, cooperativeFP16NarrowGrid,
		[]uint32{rows * inner / 2, colsPadded * inner / 2, cols, rows * cols}}
}

func cooperativeFP16GeluLinear(rows, inner, cols uint32) operator {
	colsPadded := ((cols + 63) / 64) * 64
	return operator{cooperativeFP16GeluShader, dimensions{rows, inner, cols}, cooperativeFP16Grid,
		[]uint32{rows * inner / 2, colsPadded * inner / 2, 2 * cols, rows * cols / 2}}
}

func cooperativeLinear(rows, inner, cols uint32, tile MatrixTile) operator {
	if tile.fitsTiled(inner, cols) {
		return operator{cooperativeTiledShader, dimensions{rows, inner, cols}, cooperativeTiledGrid,
			[]uint32{packedSize(rows, inner, tile.M), cols * inner / 2, 2 * cols, rows * cols}}
	}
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

func flashAttention(rows uint32) operator {
	return operator{flashAttentionShader, dimensions{rows: rows}, flashAttentionGrid,
		[]uint32{rows * 3 * hidden, rows * hidden}}
}

func (tile MatrixTile) fitsAttention() bool {
	return tile.M == 16 && tile.N == 16 && tile.K == 16 && tile.Subgroup == 32
}

func flashAttentionCoop(rows uint32) operator {
	return operator{flashAttentionCoopShader, dimensions{rows: rows}, flashAttentionCoopGrid,
		[]uint32{rows * 3 * hidden / 2, rows * hidden / 2}}
}

// Both post-projection operators update the linear output in place. The
// projection already added bias; the residual and affine weights are separate.
func skipNorm(rows uint32) operator {
	return operator{layerNormShader, dimensions{rows: rows}, normGrid,
		[]uint32{rows * hidden, rows * hidden, hidden, hidden}}
}

func skipNormSubgroup(rows uint32) operator {
	return operator{layerNormSubgroupShader, dimensions{rows: rows}, normSubgroupGrid,
		[]uint32{rows * hidden, rows * hidden, hidden, hidden}}
}

func skipNormSubgroupFP16(rows uint32) operator {
	return operator{layerNormSubgroupFP16Shader, dimensions{rows: rows}, normSubgroupGrid,
		[]uint32{rows * hidden / 2, rows * hidden / 2, hidden, hidden}}
}

func gelu(rows, cols uint32) operator {
	return operator{geluShader, dimensions{rows: rows, cols: cols}, geluGrid,
		[]uint32{rows * cols, cols}}
}

func embedNorm(rows uint32, wordWords uint32) operator {
	return operator{embedShader, dimensions{rows: rows}, normGrid,
		[]uint32{rows, wordWords, 4*hidden + maxTokens*hidden, rows * hidden}}
}

func embedNormFP16(rows uint32, wordWords uint32) operator {
	return operator{embedFP16Shader, dimensions{rows: rows}, normSubgroupGrid,
		[]uint32{rows, wordWords, 4*hidden + maxTokens*hidden, rows * hidden / 2}}
}
