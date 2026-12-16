//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

type instanceHandle uintptr
type physicalDevice uintptr

// 64-bit layouts from vulkan_core.h. The driver writes all of
// VkPhysicalDeviceProperties, including the limits the probe doesn't read.
type instanceCreateInfo struct {
	sType          uint32
	next           uintptr
	flags          uint32
	application    uintptr
	layerCount     uint32
	layers         uintptr
	extensionCount uint32
	extensions     uintptr
}

type physicalDeviceProperties struct {
	apiVersion, driverVersion, vendorID, deviceID, deviceType uint32
	name                                                      [256]byte
	_                                                         [16]byte   // pipelineCacheUUID
	_                                                         [63]uint64 // VkPhysicalDeviceLimits
	_                                                         [5]uint32  // VkPhysicalDeviceSparseProperties
}

type queueFamilyProperties struct {
	flags, count uint32
	_            uint32    // timestampValidBits
	_            [3]uint32 // minImageTransferGranularity
}
