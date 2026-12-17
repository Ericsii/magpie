//go:build !((windows || (linux && !android && cgo)) && (amd64 || arm64))

package vulkan

// Probe reports no devices on builds without a Vulkan loader.
func Probe() ([]Device, error) { return nil, nil }

// Model is unavailable on builds without a loader.
type Model struct {
	Device        string
	DriverVersion uint32
	Cooperative   MatrixTile
}

func Open(string, *Weights, func(*Model) error) (*Model, error) { return nil, nil }
func (*Model) Run(int, func([]float32)) ([]float32, error)      { return nil, ErrClosed }
func (*Model) Close()                                           {}
