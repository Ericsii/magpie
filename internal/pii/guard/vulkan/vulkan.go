// Package vulkan probes the system's Vulkan devices on demand. It does not
// need a window, a Vulkan SDK or a link-time dependency on the loader.
package vulkan

// Device describes a physical device, not a live Vulkan handle. DriverVersion
// is vendor-specific; only APIVersion uses Vulkan's version encoding.
type Device struct {
	Name          string
	APIVersion    uint32
	DriverVersion uint32
	VendorID      uint32
	DeviceID      uint32
	Type          uint32 // VkPhysicalDeviceType
	ComputeQueue  int    // first compute queue family, or -1 if none
}

// ComputeGPU excludes CPU implementations such as lavapipe even though
// they too can expose a compute queue.
func (d Device) ComputeGPU() bool {
	return d.ComputeQueue >= 0 && (d.Type == 1 || d.Type == 2 || d.Type == 3) // integrated, discrete, virtual
}
