// Package vulkan runs AstrLink Guard's encoder and classifier through the
// system loader on demand, without a window or a Vulkan SDK.
package vulkan

import "errors"

// Device describes a physical device, not a live Vulkan handle. DriverVersion
// is vendor-specific; only APIVersion uses Vulkan's version encoding.
type Device struct {
	Name          string
	APIVersion    uint32
	DriverVersion uint32
	VendorID      uint32
	DeviceID      uint32
	Type          uint32     // VkPhysicalDeviceType
	ComputeQueue  int        // first compute queue family, or -1 if none
	Cooperative   MatrixTile // zero if the encoder must use ordinary compute
}

// MatrixTile describes one subgroup FP16 multiply with FP32 accumulation.
type MatrixTile struct {
	M, N, K, Subgroup uint32
}

const (
	integratedGPU = 1
	discreteGPU   = 2
	virtualGPU    = 3
	CPU           = 4
)

// A failed accuracy probe or device loss ends initialization on CPU.
type rejectedDevice struct{ error }

// Try hardware in preference order, preserving loader order within a class.
// Virtual GPUs remain visible to diagnostics but aren't auto-selected.
func selectGPU(devices []Device, try func(int) error) (bool, error) {
	var last error
	for _, kind := range [...]uint32{discreteGPU, integratedGPU} {
		for i := range devices {
			if devices[i].Type != kind || !devices[i].ComputeGPU() {
				continue
			}
			if last = try(i); last == nil {
				return true, nil
			}
			var rejected rejectedDevice
			if errors.As(last, &rejected) {
				return false, rejected.error
			}
		}
	}
	return false, last
}

// ComputeGPU excludes CPU implementations such as lavapipe even though
// they too can expose a compute queue.
func (d Device) ComputeGPU() bool {
	return d.ComputeQueue >= 0 && (d.Type != CPU)
}
