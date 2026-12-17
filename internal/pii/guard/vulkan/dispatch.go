//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"errors"
	"fmt"
	"runtime"
)

// vulkan owns the loader and its global dispatch table. Instances must be
// closed before the loader, whose code all their entry points depend on.
type vulkan struct {
	lib                   library
	vkGetInstanceProcAddr uintptr
	vkCreateInstance      uintptr
	vkDestroyInstance     uintptr // loader entry point for cleanup if instance binding fails
}

func openVulkan(name string) (*vulkan, error) {
	return newVulkan(openLib(name))
}

// newVulkan takes ownership of lib, including on a binding error. A missing
// loader is normal on systems without Vulkan.
func newVulkan(lib library) (*vulkan, error) {
	if lib == 0 {
		return nil, nil
	}
	vk := &vulkan{lib: lib, vkGetInstanceProcAddr: lib.symbol("vkGetInstanceProcAddr")}
	if vk.vkGetInstanceProcAddr == 0 {
		vk.close()
		return nil, errors.New("Vulkan loader has no vkGetInstanceProcAddr")
	}
	vk.vkCreateInstance = getInstanceProcAddr(vk.vkGetInstanceProcAddr, 0, "vkCreateInstance")
	if vk.vkCreateInstance == 0 {
		vk.close()
		return nil, errors.New("Vulkan loader has no vkCreateInstance")
	}
	vk.vkDestroyInstance = lib.symbol("vkDestroyInstance")
	if vk.vkDestroyInstance == 0 {
		vk.close()
		return nil, errors.New("Vulkan loader has no vkDestroyInstance")
	}
	return vk, nil
}

func (vk *vulkan) close() { vk.lib.close() }

func (vk *vulkan) createInstance() (*instance, error) {
	ci := instanceCreateInfo{sType: 1}
	var version uint32
	var pins runtime.Pinner
	defer pins.Unpin()
	fn := getInstanceProcAddr(vk.vkGetInstanceProcAddr, 0, "vkEnumerateInstanceVersion")
	if fn != 0 && enumerateVersion(fn, &version) == 0 && version >= api12 {
		ci.application = &applicationInfo{apiVersion: min(version, api13)}
		pins.Pin(ci.application)
	}
	var handle instanceHandle
	r := createInstance(vk.vkCreateInstance, &ci, &handle)
	if r == -9 { // VK_ERROR_INCOMPATIBLE_DRIVER: no ICD can create an instance
		return nil, nil
	}
	if r != 0 {
		return nil, fmt.Errorf("vkCreateInstance: VkResult %d", r)
	}
	i, err := vk.bindInstance(handle)
	if err == nil && ci.application != nil {
		i.apiVersion = ci.application.apiVersion
		i.bindCooperative(vk.vkGetInstanceProcAddr)
	}
	return i, err
}
