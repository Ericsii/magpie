//go:build windows && (amd64 || arm64)

package vulkan

import "golang.org/x/sys/windows"

const loaderName = "vulkan-1.dll"

type library windows.Handle

func openLib(name string) library {
	h, _ := windows.LoadLibraryEx(name, 0, windows.LOAD_LIBRARY_SEARCH_SYSTEM32)
	return library(h)
}

func (lib library) symbol(name string) uintptr {
	addr, _ := windows.GetProcAddress(windows.Handle(lib), name)
	return addr
}

func (lib library) close() { windows.FreeLibrary(windows.Handle(lib)) }
