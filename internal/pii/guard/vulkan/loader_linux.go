//go:build linux && !android && cgo && (amd64 || arm64)

package vulkan

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

static uintptr_t vk_open(const char *name) {
	return (uintptr_t)dlopen(name, RTLD_NOW | RTLD_LOCAL);
}
static uintptr_t vk_sym(uintptr_t lib, const char *name) {
	return (uintptr_t)dlsym((void *)lib, name);
}
static void vk_close(uintptr_t lib) {
	dlclose((void *)lib);
}
*/
import "C"

import "unsafe"

const loaderName = "libvulkan.so.1"

type library uintptr

func openLib(name string) library {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))
	return library(C.vk_open(s))
}

func (lib library) symbol(name string) uintptr {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))
	return uintptr(C.vk_sym(C.uintptr_t(lib), s))
}

func (lib library) close() { C.vk_close(C.uintptr_t(lib)) }
