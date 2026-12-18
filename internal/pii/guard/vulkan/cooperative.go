//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"bytes"
	"runtime"
	"unsafe"
)

const (
	api12             = 1<<22 | 2<<12
	api13             = 1<<22 | 3<<12
	matrixExtension   = "VK_KHR_cooperative_matrix"
	subgroupExtension = "VK_EXT_subgroup_size_control"
)

type extensionProperty struct {
	name    [256]byte
	version uint32
}

type matrixProperty struct {
	sType             uint32
	next              uintptr
	m, n, k           uint32
	a, b, c, result   uint32
	saturating, scope uint32
}

// VkPhysicalDeviceFeatures2 and the optional device feature chain. Query and
// enable separate chains so unsupported/unneeded bits are never requested.
type features2 struct {
	sType    uint32
	next     *matrixFeatures
	features [55]uint32
}

type matrixFeatures struct {
	sType          uint32
	next           *memoryModelFeatures
	matrix, robust uint32
}

type memoryModelFeatures struct {
	sType                uint32
	next                 *float16Features
	model, scope, chains uint32
}

type float16Features struct {
	sType         uint32
	next          *storage16Features
	float16, int8 uint32
}

type storage16Features struct {
	sType                      uint32
	next                       *subgroupFeatures
	storage, uniform, push, io uint32
}

type subgroupFeatures struct {
	sType         uint32
	next          uintptr
	control, full uint32
}

func matrixChain(pins *runtime.Pinner, enable uint32) *matrixFeatures {
	sub := &subgroupFeatures{sType: 1000225002, full: enable}
	storage := &storage16Features{sType: 1000083000, next: sub, storage: enable}
	half := &float16Features{sType: 1000082000, next: storage, float16: enable}
	memory := &memoryModelFeatures{sType: 1000211000, next: half, model: enable}
	matrix := &matrixFeatures{sType: 1000506000, next: memory, matrix: enable}
	pins.Pin(sub)
	pins.Pin(storage)
	pins.Pin(half)
	pins.Pin(memory)
	pins.Pin(matrix)
	return matrix
}

func (f *matrixFeatures) supported() bool {
	memory := f.next
	half := memory.next
	storage := half.next
	return f.matrix != 0 && memory.model != 0 && half.float16 != 0 && storage.storage != 0 && storage.next.full != 0
}

type properties2 struct {
	sType      uint32
	next       *matrixStages
	properties physicalDeviceProperties
}

type matrixStages struct {
	sType  uint32
	next   *subgroupProperties
	stages uint32
}

type subgroupProperties struct {
	sType                          uint32
	next                           uintptr
	size, stages, operations, quad uint32
}

func (i *instance) bindCooperative(proc uintptr) {
	lookup := func(name string) uintptr { return getInstanceProcAddr(proc, i.handle, name) }
	i.vkEnumerateDeviceExtensionProperties = lookup("vkEnumerateDeviceExtensionProperties")
	i.vkGetPhysicalDeviceProperties2 = lookup("vkGetPhysicalDeviceProperties2")
	i.vkGetPhysicalDeviceFeatures2 = lookup("vkGetPhysicalDeviceFeatures2")
	i.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = lookup("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
}

func matrixExtensions(api uint32, props []extensionProperty) bool {
	matrix, full := false, api >= api13
	for j := range props {
		name, _, _ := bytes.Cut(props[j].name[:], []byte{0})
		switch string(name) {
		case matrixExtension:
			matrix = true
		case subgroupExtension:
			full = true
		}
	}
	return api >= api12 && matrix && full
}

// An optional query failure must never disable a working core compute device.
func (i *instance) cooperativeTile(pd physicalDevice, version uint32) MatrixTile {
	api := min(version, i.apiVersion)
	ext, matrices := i.vkEnumerateDeviceExtensionProperties, i.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
	if api < api12 || ext == 0 || matrices == 0 || i.vkGetPhysicalDeviceFeatures2 == 0 || i.vkGetPhysicalDeviceProperties2 == 0 {
		return MatrixTile{}
	}
	var n uint32
	if enumerateExtensions(ext, pd, &n, nil) != 0 || n == 0 {
		return MatrixTile{}
	}
	exts := make([]extensionProperty, n)
	if enumerateExtensions(ext, pd, &n, &exts[0]) != 0 || !matrixExtensions(api, exts[:n]) {
		return MatrixTile{}
	}
	var pins runtime.Pinner
	defer pins.Unpin()
	features := features2{sType: 1000059000, next: matrixChain(&pins, 0)}
	queryPhysicalDevice(i.vkGetPhysicalDeviceFeatures2, pd, unsafe.Pointer(&features))
	if !features.next.supported() {
		return MatrixTile{}
	}
	sub := &subgroupProperties{sType: 1000094000}
	stages := &matrixStages{sType: 1000506002, next: sub}
	pins.Pin(sub)
	pins.Pin(stages)
	props := properties2{sType: 1000059001, next: stages}
	queryPhysicalDevice(i.vkGetPhysicalDeviceProperties2, pd, unsafe.Pointer(&props))
	const subgroupArithmeticAndShuffle = 0x4 | 0x8
	if stages.stages&sub.stages&computeStage == 0 || sub.operations&subgroupArithmeticAndShuffle != subgroupArithmeticAndShuffle {
		return MatrixTile{}
	}
	if enumerateMatrices(matrices, pd, &n, nil) != 0 || n == 0 {
		return MatrixTile{}
	}
	list := make([]matrixProperty, n)
	for j := range list {
		list[j].sType = 1000506001
	}
	if enumerateMatrices(matrices, pd, &n, &list[0]) != 0 {
		return MatrixTile{}
	}
	return chooseTile(sub.size, list[:n])
}

func chooseTile(subgroup uint32, list []matrixProperty) MatrixTile {
	// One full subgroup per workgroup. The epilogue uses at most 4 KiB
	// shared memory and adjacent column fragments reuse each A load.
	if subgroup == 0 || subgroup > 128 || subgroup&(subgroup-1) != 0 {
		return MatrixTile{}
	}
	const fp16, fp32, subgroupScope = 0, 1, 3
	var best MatrixTile
	for _, p := range list {
		if p.scope != subgroupScope || p.saturating != 0 || p.a != fp16 || p.b != fp16 || p.c != fp32 || p.result != fp32 {
			continue
		}
		// K-step loads and the second FP32 fragment store stay 16-byte aligned.
		if p.m == 0 || p.n == 0 || p.k == 0 || p.n%4 != 0 || p.k%8 != 0 || p.m > 32 || p.n > 32 || p.k > 64 || p.m*p.n > 512 || maxTokens%p.m != 0 || hidden%(2*p.n) != 0 || hidden%p.k != 0 {
			continue
		}
		if p.m*p.n*p.k > best.M*best.N*best.K {
			best = MatrixTile{p.m, p.n, p.k, subgroup}
		}
	}
	return best
}

func (ci *deviceCreateInfo) enableCooperative(pins *runtime.Pinner, version uint32) {
	ci.next = matrixChain(pins, 1)
	var names [2]*byte
	for j, s := range [...]string{matrixExtension, subgroupExtension} {
		if j == 1 && version >= api13 {
			break
		}
		name := []byte(s + "\x00")
		pins.Pin(&name[0])
		names[j] = &name[0]
		ci.extensionCount++
	}
	pins.Pin(&names[0])
	ci.extensions = &names[0]
}
