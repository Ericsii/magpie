//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import "fmt"

// Instance commands are resolved for this handle, never shared across instances.
type instance struct {
	handle                                                       instanceHandle
	vkDestroyInstance                                            uintptr
	vkEnumeratePhysicalDevices                                   uintptr
	vkGetPhysicalDeviceProperties                                uintptr
	vkGetPhysicalDeviceQueueFamilyProperties                     uintptr
	vkGetPhysicalDeviceMemoryProperties                          uintptr
	vkCreateDevice                                               uintptr
	vkDestroyDevice                                              uintptr
	vkGetDeviceProcAddr                                          uintptr
	apiVersion                                                   uint32
	vkEnumerateDeviceExtensionProperties                         uintptr
	vkGetPhysicalDeviceFeatures2, vkGetPhysicalDeviceProperties2 uintptr
	vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR            uintptr
}

func (vk *vulkan) bindInstance(handle instanceHandle) (*instance, error) {
	i := &instance{handle: handle}
	for _, cmd := range []struct {
		name string
		addr *uintptr
	}{
		{"vkDestroyInstance", &i.vkDestroyInstance},
		{"vkEnumeratePhysicalDevices", &i.vkEnumeratePhysicalDevices},
		{"vkGetPhysicalDeviceProperties", &i.vkGetPhysicalDeviceProperties},
		{"vkGetPhysicalDeviceQueueFamilyProperties", &i.vkGetPhysicalDeviceQueueFamilyProperties},
		{"vkGetPhysicalDeviceMemoryProperties", &i.vkGetPhysicalDeviceMemoryProperties},
		{"vkCreateDevice", &i.vkCreateDevice},
		{"vkDestroyDevice", &i.vkDestroyDevice},
		{"vkGetDeviceProcAddr", &i.vkGetDeviceProcAddr},
	} {
		*cmd.addr = getInstanceProcAddr(vk.vkGetInstanceProcAddr, handle, cmd.name)
		if *cmd.addr == 0 {
			destroyInstance(vk.vkDestroyInstance, handle)
			return nil, fmt.Errorf("Vulkan instance has no %s", cmd.name)
		}
	}
	return i, nil
}

func (i *instance) close() { destroyInstance(i.vkDestroyInstance, i.handle) }

func (i *instance) physicalDevices() ([]physicalDevice, error) {
	var n uint32
	if r := enumerateDevices(i.vkEnumeratePhysicalDevices, i.handle, &n, nil); r != 0 {
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices: VkResult %d", r)
	}
	if n == 0 {
		return nil, nil
	}
	handles := make([]physicalDevice, n)
	if r := enumerateDevices(i.vkEnumeratePhysicalDevices, i.handle, &n, &handles[0]); r != 0 {
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices: VkResult %d", r)
	}
	return handles[:n], nil
}

func (i *instance) properties(device physicalDevice) *physicalDeviceProperties {
	var p physicalDeviceProperties
	getProperties(i.vkGetPhysicalDeviceProperties, device, &p)
	return &p
}

func (i *instance) queueFamilies(device physicalDevice) []queueFamilyProperties {
	var n uint32
	getQueueFamilies(i.vkGetPhysicalDeviceQueueFamilyProperties, device, &n, nil)
	if n == 0 {
		return nil
	}
	queues := make([]queueFamilyProperties, n)
	getQueueFamilies(i.vkGetPhysicalDeviceQueueFamilyProperties, device, &n, &queues[0])
	return queues[:n]
}
