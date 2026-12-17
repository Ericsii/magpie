//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

type instanceHandle uintptr
type physicalDevice uintptr

// 64-bit layouts from vulkan_core.h. The driver writes the entire
// VkPhysicalDeviceProperties even when we only read a few fields.
type applicationInfo struct {
	sType                     uint32
	next, name                uintptr
	version                   uint32
	engine                    uintptr
	engineVersion, apiVersion uint32
}

type instanceCreateInfo struct {
	sType          uint32
	next           uintptr
	flags          uint32
	application    *applicationInfo
	layerCount     uint32
	layers         uintptr
	extensionCount uint32
	extensions     uintptr
}

type physicalDeviceProperties struct {
	apiVersion, driverVersion, vendorID, deviceID, deviceType uint32
	name                                                      [256]byte
	_                                                         [16]byte // pipelineCacheUUID
	limits                                                    physicalDeviceLimits
	_                                                         [5]uint32 // VkPhysicalDeviceSparseProperties
}

// Only expose the limits used by the compute path, retaining the 64-bit
// alignment and size of the remaining Vulkan 1.0 fields.
type physicalDeviceLimits struct {
	_                     [7]uint32
	maxStorageBufferRange uint32
	_                     [59]uint64
}

type queueFamilyProperties struct {
	flags, count uint32
	_            uint32    // timestampValidBits
	_            [3]uint32 // minImageTransferGranularity
}
