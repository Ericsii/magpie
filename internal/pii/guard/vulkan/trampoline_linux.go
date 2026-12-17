//go:build linux && !android && cgo && (amd64 || arm64)

package vulkan

/*
#include <stdint.h>
#include <stdlib.h>

// Use the Vulkan core calling signatures without requiring SDK headers.
typedef void (*vk_proc)(void);
static uintptr_t vk_instance_proc(uintptr_t fn, uintptr_t instance, const char *name) {
	return (uintptr_t)((vk_proc (*)(void *, const char *))fn)((void *)instance, name);
}
static int32_t vk_create(uintptr_t fn, const void *info, void *out) {
	return ((int32_t (*)(const void *, const void *, void *))fn)(info, NULL, out);
}
static void vk_destroy(uintptr_t fn, uintptr_t instance) {
	((void (*)(void *, const void *))fn)((void *)instance, NULL);
}
static int32_t vk_version(uintptr_t fn, uint32_t *version) {
	return ((int32_t (*)(uint32_t *))fn)(version);
}
static int32_t vk_extensions(uintptr_t fn, uintptr_t device, uint32_t *count, void *out) {
	return ((int32_t (*)(void *, const char *, uint32_t *, void *))fn)((void *)device, NULL, count, out);
}
static int32_t vk_enumerate(uintptr_t fn, uintptr_t instance, uint32_t *count, void *out) {
	return ((int32_t (*)(void *, uint32_t *, void *))fn)((void *)instance, count, out);
}
static void vk_properties(uintptr_t fn, uintptr_t device, void *out) {
	((void (*)(void *, void *))fn)((void *)device, out);
}
static void vk_families(uintptr_t fn, uintptr_t device, uint32_t *count, void *out) {
	((void (*)(void *, uint32_t *, void *))fn)((void *)device, count, out);
}
*/
import "C"

import "unsafe"

func getInstanceProcAddr(fn uintptr, instance instanceHandle, name string) uintptr {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))
	return uintptr(C.vk_instance_proc(C.uintptr_t(fn), C.uintptr_t(instance), s))
}

func createInstance(fn uintptr, ci *instanceCreateInfo, out *instanceHandle) int32 {
	return int32(C.vk_create(C.uintptr_t(fn), unsafe.Pointer(ci), unsafe.Pointer(out)))
}

func destroyInstance(fn uintptr, instance instanceHandle) {
	C.vk_destroy(C.uintptr_t(fn), C.uintptr_t(instance))
}

func enumerateDevices(fn uintptr, instance instanceHandle, count *uint32, out *physicalDevice) int32 {
	return int32(C.vk_enumerate(C.uintptr_t(fn), C.uintptr_t(instance), (*C.uint32_t)(count), unsafe.Pointer(out)))
}

func getProperties(fn uintptr, device physicalDevice, out *physicalDeviceProperties) {
	C.vk_properties(C.uintptr_t(fn), C.uintptr_t(device), unsafe.Pointer(out))
}

func enumerateVersion(fn uintptr, version *uint32) int32 {
	return int32(C.vk_version(C.uintptr_t(fn), (*C.uint32_t)(version)))
}

func enumerateExtensions(fn uintptr, pd physicalDevice, count *uint32, out *extensionProperty) int32 {
	return int32(C.vk_extensions(C.uintptr_t(fn), C.uintptr_t(pd), (*C.uint32_t)(count), unsafe.Pointer(out)))
}

func enumerateMatrices(fn uintptr, pd physicalDevice, count *uint32, out *matrixProperty) int32 {
	return int32(C.vk_enumerate(C.uintptr_t(fn), C.uintptr_t(pd), (*C.uint32_t)(count), unsafe.Pointer(out)))
}

func queryPhysicalDevice(fn uintptr, pd physicalDevice, out unsafe.Pointer) {
	C.vk_properties(C.uintptr_t(fn), C.uintptr_t(pd), out)
}

func getQueueFamilies(fn uintptr, device physicalDevice, count *uint32, out *queueFamilyProperties) {
	C.vk_families(C.uintptr_t(fn), C.uintptr_t(device), (*C.uint32_t)(count), unsafe.Pointer(out))
}
