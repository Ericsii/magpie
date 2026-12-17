//go:build windows && (amd64 || arm64)

package vulkan

import (
	"syscall"
	"unsafe"
)

func getInstanceProcAddr(fn uintptr, instance instanceHandle, name string) uintptr {
	s, err := syscall.BytePtrFromString(name)
	if err != nil {
		return 0
	}
	addr, _, _ := syscall.SyscallN(fn, uintptr(instance), uintptr(unsafe.Pointer(s)))
	return addr
}

func createInstance(fn uintptr, ci *instanceCreateInfo, out *instanceHandle) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(unsafe.Pointer(ci)), 0, uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func destroyInstance(fn uintptr, instance instanceHandle) {
	syscall.SyscallN(fn, uintptr(instance), 0)
}

func enumerateDevices(fn uintptr, instance instanceHandle, count *uint32, out *physicalDevice) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(instance), uintptr(unsafe.Pointer(count)), uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func getProperties(fn uintptr, device physicalDevice, out *physicalDeviceProperties) {
	syscall.SyscallN(fn, uintptr(device), uintptr(unsafe.Pointer(out)))
}

func enumerateVersion(fn uintptr, version *uint32) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(unsafe.Pointer(version)))
	return int32(r)
}

func enumerateExtensions(fn uintptr, pd physicalDevice, count *uint32, out *extensionProperty) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(pd), 0, uintptr(unsafe.Pointer(count)), uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func enumerateMatrices(fn uintptr, pd physicalDevice, count *uint32, out *matrixProperty) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(pd), uintptr(unsafe.Pointer(count)), uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func queryPhysicalDevice(fn uintptr, pd physicalDevice, out unsafe.Pointer) {
	syscall.SyscallN(fn, uintptr(pd), uintptr(out))
}

func getQueueFamilies(fn uintptr, device physicalDevice, count *uint32, out *queueFamilyProperties) {
	syscall.SyscallN(fn, uintptr(device), uintptr(unsafe.Pointer(count)), uintptr(unsafe.Pointer(out)))
}
