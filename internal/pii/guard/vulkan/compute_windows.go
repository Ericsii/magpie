//go:build windows && (amd64 || arm64)

package vulkan

import (
	"syscall"
	"unsafe"
)

func getDeviceProcAddr(fn uintptr, d deviceHandle, name string) uintptr {
	s, err := syscall.BytePtrFromString(name)
	if err != nil {
		return 0
	}
	addr, _, _ := syscall.SyscallN(fn, uintptr(d), uintptr(unsafe.Pointer(s)))
	return addr
}

func getMemoryProperties(fn uintptr, pd physicalDevice, out *memoryProperties) {
	syscall.SyscallN(fn, uintptr(pd), uintptr(unsafe.Pointer(out)))
}

func createDevice(fn uintptr, pd physicalDevice, ci *deviceCreateInfo, out *deviceHandle) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(pd), uintptr(unsafe.Pointer(ci)), 0, uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func destroyDevice(fn uintptr, d deviceHandle) {
	syscall.SyscallN(fn, uintptr(d), 0)
}

func getDeviceQueue(fn uintptr, d deviceHandle, family uint32, out *queueHandle) {
	syscall.SyscallN(fn, uintptr(d), uintptr(family), 0, uintptr(unsafe.Pointer(out)))
}

func createObject(fn uintptr, d deviceHandle, info unsafe.Pointer, out *uintptr) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(d), uintptr(info), 0, uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func destroyObject(fn uintptr, d deviceHandle, h uintptr) {
	syscall.SyscallN(fn, uintptr(d), h, 0)
}

func getBufferRequirements(fn uintptr, d deviceHandle, h uintptr, out *memoryRequirements) {
	syscall.SyscallN(fn, uintptr(d), h, uintptr(unsafe.Pointer(out)))
}

func bindBufferMemory(fn uintptr, d deviceHandle, h, mem uintptr) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(d), h, mem, 0)
	return int32(r)
}

func mapMemory(fn uintptr, d deviceHandle, mem uintptr, size uint64, out *unsafe.Pointer) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(d), mem, 0, uintptr(size), 0, uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func unmapMemory(fn uintptr, d deviceHandle, mem uintptr) {
	syscall.SyscallN(fn, uintptr(d), mem)
}

func createPipeline(fn uintptr, d deviceHandle, info *computePipelineCreateInfo, out *uintptr) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(d), 0, 1, uintptr(unsafe.Pointer(info)), 0, uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func allocateSet(fn uintptr, d deviceHandle, info *descriptorSetAllocateInfo, out *uintptr) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(d), uintptr(unsafe.Pointer(info)), uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func updateSets(fn uintptr, d deviceHandle, count uint32, writes *writeDescriptorSet) {
	syscall.SyscallN(fn, uintptr(d), uintptr(count), uintptr(unsafe.Pointer(writes)), 0, 0)
}

func allocateCommand(fn uintptr, d deviceHandle, info *commandBufferAllocateInfo, out *commandHandle) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(d), uintptr(unsafe.Pointer(info)), uintptr(unsafe.Pointer(out)))
	return int32(r)
}

func beginCommand(fn uintptr, cmd commandHandle, info *commandBufferBeginInfo) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(cmd), uintptr(unsafe.Pointer(info)))
	return int32(r)
}

func bindPipeline(fn uintptr, cmd commandHandle, pipeline uintptr) {
	syscall.SyscallN(fn, uintptr(cmd), 1, pipeline)
}

func bindSet(fn uintptr, cmd commandHandle, layout uintptr, set *uintptr) {
	syscall.SyscallN(fn, uintptr(cmd), 1, layout, 0, 1, uintptr(unsafe.Pointer(set)), 0, 0)
}

func pushConstants(fn uintptr, cmd commandHandle, layout uintptr, dims *dimensions) {
	syscall.SyscallN(fn, uintptr(cmd), layout, computeStage, 0, unsafe.Sizeof(*dims), uintptr(unsafe.Pointer(dims)))
}

func dispatch(fn uintptr, cmd commandHandle, x, y, z uint32) {
	syscall.SyscallN(fn, uintptr(cmd), uintptr(x), uintptr(y), uintptr(z))
}

func copyBuffer(fn uintptr, cmd commandHandle, src, dst uintptr, region *bufferCopy) {
	syscall.SyscallN(fn, uintptr(cmd), src, dst, 1, uintptr(unsafe.Pointer(region)))
}

func pipelineBarrier(fn uintptr, cmd commandHandle, src, dst uint32, barrier *memoryBarrier) {
	syscall.SyscallN(fn, uintptr(cmd), uintptr(src), uintptr(dst), 0, 1, uintptr(unsafe.Pointer(barrier)), 0, 0, 0, 0)
}

func endCommand(fn uintptr, cmd commandHandle) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(cmd))
	return int32(r)
}

func queueSubmit(fn uintptr, queue queueHandle, info *submitInfo, fence uintptr) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(queue), 1, uintptr(unsafe.Pointer(info)), fence)
	return int32(r)
}

func waitFence(fn uintptr, d deviceHandle, fence *uintptr) int32 {
	const timeoutMax = ^uintptr(0)
	r, _, _ := syscall.SyscallN(fn, uintptr(d), 1, uintptr(unsafe.Pointer(fence)), 1, timeoutMax)
	return int32(r)
}

func resetFence(fn uintptr, d deviceHandle, fence *uintptr) int32 {
	r, _, _ := syscall.SyscallN(fn, uintptr(d), 1, uintptr(unsafe.Pointer(fence)))
	return int32(r)
}
