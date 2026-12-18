//go:build linux && !android && cgo && (amd64 || arm64)

package vulkan

/*
#include <stdint.h>
#include <stdlib.h>

typedef void (*device_proc)(void);
static uintptr_t deviceProc(uintptr_t fn, uintptr_t d, const char *name) {
	return (uintptr_t)((device_proc (*)(void *, const char *))fn)((void *)d, name);
}
static void properties(uintptr_t fn, uintptr_t h, void *out) {
	((void (*)(void *, void *))fn)((void *)h, out);
}
static void destroyDevice(uintptr_t fn, uintptr_t d) {
	((void (*)(void *, const void *))fn)((void *)d, NULL);
}
static void queue(uintptr_t fn, uintptr_t d, uint32_t family, void *out) {
	((void (*)(void *, uint32_t, uint32_t, void *))fn)((void *)d, family, 0, out);
}
static int32_t create(uintptr_t fn, uintptr_t h, const void *info, void *out) {
	return ((int32_t (*)(void *, const void *, const void *, void *))fn)((void *)h, info, NULL, out);
}
static void destroy(uintptr_t fn, uintptr_t d, uintptr_t h) {
	((void (*)(void *, void *, const void *))fn)((void *)d, (void *)h, NULL);
}
static void requirements(uintptr_t fn, uintptr_t d, uintptr_t buffer, void *out) {
	((void (*)(void *, void *, void *))fn)((void *)d, (void *)buffer, out);
}
static int32_t bindMemory(uintptr_t fn, uintptr_t d, uintptr_t buffer, uintptr_t memory) {
	return ((int32_t (*)(void *, void *, void *, uint64_t))fn)((void *)d, (void *)buffer, (void *)memory, 0);
}
static int32_t mapMemory(uintptr_t fn, uintptr_t d, uintptr_t memory, uint64_t size, void **out) {
	return ((int32_t (*)(void *, void *, uint64_t, uint64_t, uint32_t, void **))fn)((void *)d, (void *)memory, 0, size, 0, out);
}
static void unmapMemory(uintptr_t fn, uintptr_t d, uintptr_t memory) {
	((void (*)(void *, void *))fn)((void *)d, (void *)memory);
}
static int32_t allocate(uintptr_t fn, uintptr_t d, const void *info, void *out) {
	return ((int32_t (*)(void *, const void *, void *))fn)((void *)d, info, out);
}
static int32_t pipeline(uintptr_t fn, uintptr_t d, const void *info, void *out) {
	return ((int32_t (*)(void *, void *, uint32_t, const void *, const void *, void *))fn)((void *)d, NULL, 1, info, NULL, out);
}
static void update(uintptr_t fn, uintptr_t d, uint32_t n, const void *writes) {
	((void (*)(void *, uint32_t, const void *, uint32_t, const void *))fn)((void *)d, n, writes, 0, NULL);
}
static int32_t begin(uintptr_t fn, uintptr_t cmd, const void *info) {
	return ((int32_t (*)(void *, const void *))fn)((void *)cmd, info);
}
static void bindPipeline(uintptr_t fn, uintptr_t cmd, uintptr_t pipeline) {
	((void (*)(void *, uint32_t, void *))fn)((void *)cmd, 1, (void *)pipeline);
}
static void bindSet(uintptr_t fn, uintptr_t cmd, uintptr_t layout, const void *set) {
	((void (*)(void *, uint32_t, void *, uint32_t, uint32_t, const void *, uint32_t, const void *))fn)(
		(void *)cmd, 1, (void *)layout, 0, 1, set, 0, NULL);
}
static void pushConstants(uintptr_t fn, uintptr_t cmd, uintptr_t layout, uint32_t stage, uint32_t size, const void *data) {
	((void (*)(void *, void *, uint32_t, uint32_t, uint32_t, const void *))fn)(
		(void *)cmd, (void *)layout, stage, 0, size, data);
}
static void dispatch(uintptr_t fn, uintptr_t cmd, uint32_t x, uint32_t y, uint32_t z) {
	((void (*)(void *, uint32_t, uint32_t, uint32_t))fn)((void *)cmd, x, y, z);
}
static void copyBuffer(uintptr_t fn, uintptr_t cmd, uintptr_t src, uintptr_t dst, const void *region) {
	((void (*)(void *, void *, void *, uint32_t, const void *))fn)((void *)cmd, (void *)src, (void *)dst, 1, region);
}
static void barrier(uintptr_t fn, uintptr_t cmd, uint32_t src, uint32_t dst, const void *info) {
	((void (*)(void *, uint32_t, uint32_t, uint32_t, uint32_t, const void *, uint32_t, const void *, uint32_t, const void *))fn)(
		(void *)cmd, src, dst, 0, 1, info, 0, NULL, 0, NULL);
}
static int32_t submit(uintptr_t fn, uintptr_t queue, const void *info, uintptr_t fence) {
	return ((int32_t (*)(void *, uint32_t, const void *, void *))fn)((void *)queue, 1, info, (void *)fence);
}
static int32_t waitForFence(uintptr_t fn, uintptr_t d, const void *fence) {
	return ((int32_t (*)(void *, uint32_t, const void *, uint32_t, uint64_t))fn)((void *)d, 1, fence, 1, UINT64_MAX);
}
static int32_t resetForFence(uintptr_t fn, uintptr_t d, const void *fence) {
	return ((int32_t (*)(void *, uint32_t, const void *))fn)((void *)d, 1, fence);
}
static int32_t finish(uintptr_t fn, uintptr_t h) {
	return ((int32_t (*)(void *))fn)((void *)h);
}
*/
import "C"

import "unsafe"

func getDeviceProcAddr(fn uintptr, d deviceHandle, name string) uintptr {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))
	return uintptr(C.deviceProc(C.uintptr_t(fn), C.uintptr_t(d), s))
}

func getMemoryProperties(fn uintptr, pd physicalDevice, out *memoryProperties) {
	C.properties(C.uintptr_t(fn), C.uintptr_t(pd), unsafe.Pointer(out))
}

func createDevice(fn uintptr, pd physicalDevice, ci *deviceCreateInfo, out *deviceHandle) int32 {
	return int32(C.create(C.uintptr_t(fn), C.uintptr_t(pd), unsafe.Pointer(ci), unsafe.Pointer(out)))
}

func destroyDevice(fn uintptr, d deviceHandle) {
	C.destroyDevice(C.uintptr_t(fn), C.uintptr_t(d))
}

func getDeviceQueue(fn uintptr, d deviceHandle, family uint32, out *queueHandle) {
	C.queue(C.uintptr_t(fn), C.uintptr_t(d), C.uint32_t(family), unsafe.Pointer(out))
}

func createObject(fn uintptr, d deviceHandle, info unsafe.Pointer, out *uintptr) int32 {
	return int32(C.create(C.uintptr_t(fn), C.uintptr_t(d), info, unsafe.Pointer(out)))
}

func destroyObject(fn uintptr, d deviceHandle, h uintptr) {
	C.destroy(C.uintptr_t(fn), C.uintptr_t(d), C.uintptr_t(h))
}

func getBufferRequirements(fn uintptr, d deviceHandle, h uintptr, out *memoryRequirements) {
	C.requirements(C.uintptr_t(fn), C.uintptr_t(d), C.uintptr_t(h), unsafe.Pointer(out))
}

func bindBufferMemory(fn uintptr, d deviceHandle, h, mem uintptr) int32 {
	return int32(C.bindMemory(C.uintptr_t(fn), C.uintptr_t(d), C.uintptr_t(h), C.uintptr_t(mem)))
}

func mapMemory(fn uintptr, d deviceHandle, mem uintptr, size uint64, out *unsafe.Pointer) int32 {
	return int32(C.mapMemory(C.uintptr_t(fn), C.uintptr_t(d), C.uintptr_t(mem), C.uint64_t(size), out))
}

func unmapMemory(fn uintptr, d deviceHandle, mem uintptr) {
	C.unmapMemory(C.uintptr_t(fn), C.uintptr_t(d), C.uintptr_t(mem))
}

func createPipeline(fn uintptr, d deviceHandle, info *computePipelineCreateInfo, out *uintptr) int32 {
	return int32(C.pipeline(C.uintptr_t(fn), C.uintptr_t(d), unsafe.Pointer(info), unsafe.Pointer(out)))
}

func allocateSet(fn uintptr, d deviceHandle, info *descriptorSetAllocateInfo, out *uintptr) int32 {
	return int32(C.allocate(C.uintptr_t(fn), C.uintptr_t(d), unsafe.Pointer(info), unsafe.Pointer(out)))
}

func updateSets(fn uintptr, d deviceHandle, count uint32, writes *writeDescriptorSet) {
	C.update(C.uintptr_t(fn), C.uintptr_t(d), C.uint32_t(count), unsafe.Pointer(writes))
}

func allocateCommand(fn uintptr, d deviceHandle, info *commandBufferAllocateInfo, out *commandHandle) int32 {
	return int32(C.allocate(C.uintptr_t(fn), C.uintptr_t(d), unsafe.Pointer(info), unsafe.Pointer(out)))
}

func beginCommand(fn uintptr, cmd commandHandle, info *commandBufferBeginInfo) int32 {
	return int32(C.begin(C.uintptr_t(fn), C.uintptr_t(cmd), unsafe.Pointer(info)))
}

func bindPipeline(fn uintptr, cmd commandHandle, pipeline uintptr) {
	C.bindPipeline(C.uintptr_t(fn), C.uintptr_t(cmd), C.uintptr_t(pipeline))
}

func bindSet(fn uintptr, cmd commandHandle, layout uintptr, set *uintptr) {
	C.bindSet(C.uintptr_t(fn), C.uintptr_t(cmd), C.uintptr_t(layout), unsafe.Pointer(set))
}

func pushConstants(fn uintptr, cmd commandHandle, layout uintptr, dims *dimensions) {
	C.pushConstants(C.uintptr_t(fn), C.uintptr_t(cmd), C.uintptr_t(layout), computeStage, C.uint32_t(unsafe.Sizeof(*dims)), unsafe.Pointer(dims))
}

func dispatch(fn uintptr, cmd commandHandle, x, y, z uint32) {
	C.dispatch(C.uintptr_t(fn), C.uintptr_t(cmd), C.uint32_t(x), C.uint32_t(y), C.uint32_t(z))
}

func copyBuffer(fn uintptr, cmd commandHandle, src, dst uintptr, region *bufferCopy) {
	C.copyBuffer(C.uintptr_t(fn), C.uintptr_t(cmd), C.uintptr_t(src), C.uintptr_t(dst), unsafe.Pointer(region))
}

func pipelineBarrier(fn uintptr, cmd commandHandle, src, dst uint32, barrier *memoryBarrier) {
	C.barrier(C.uintptr_t(fn), C.uintptr_t(cmd), C.uint32_t(src), C.uint32_t(dst), unsafe.Pointer(barrier))
}

func endCommand(fn uintptr, cmd commandHandle) int32 {
	return int32(C.finish(C.uintptr_t(fn), C.uintptr_t(cmd)))
}

func queueSubmit(fn uintptr, queue queueHandle, info *submitInfo, fence uintptr) int32 {
	return int32(C.submit(C.uintptr_t(fn), C.uintptr_t(queue), unsafe.Pointer(info), C.uintptr_t(fence)))
}

func waitFence(fn uintptr, d deviceHandle, fence *uintptr) int32 {
	return int32(C.waitForFence(C.uintptr_t(fn), C.uintptr_t(d), unsafe.Pointer(fence)))
}

func resetFence(fn uintptr, d deviceHandle, fence *uintptr) int32 {
	return int32(C.resetForFence(C.uintptr_t(fn), C.uintptr_t(d), unsafe.Pointer(fence)))
}
