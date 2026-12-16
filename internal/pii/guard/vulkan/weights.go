package vulkan

import "errors"

// Matrix is one linear projection. Values are contiguous by output column,
// with one scale, zero point and bias per column.
type Matrix struct {
	Values      []int8
	Scale, Bias []float32
	Zero        []int32
}

// Layer contains the four projections and the two residual normalizations
// of one AstrLink encoder layer. Smooth scales the GELU output.
type Layer struct {
	QKV, Attention, Up, Down             Matrix
	Gamma1, Beta1, Gamma2, Beta2, Smooth []float32
}

// Weights borrows the downloaded model's arrays only for the duration of Open.
type Weights struct {
	Layers     [12]Layer
	Classifier Matrix
}

// ErrClosed means the caller has released this model, not a driver failure.
var ErrClosed = errors.New("Vulkan model closed")
