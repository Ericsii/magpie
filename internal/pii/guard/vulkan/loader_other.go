//go:build !((windows || (linux && !android && cgo)) && (amd64 || arm64))

package vulkan

// Probe reports no devices on builds without a Vulkan loader.
func Probe() ([]Device, error) { return nil, nil }
