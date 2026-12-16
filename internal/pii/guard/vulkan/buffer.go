//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"errors"
	"fmt"
	"unsafe"
)

// A buffer is one host-coherent storage allocation. Its mapping is valid
// until close; the host only accesses it between synchronous submissions.
type buffer struct {
	device         *device
	handle, memory uintptr
	data           []float32
}

func (m *memoryProperties) coherentType(bits uint32) (uint32, bool) {
	const required = 0x2 | 0x4 // HOST_VISIBLE | HOST_COHERENT
	for i := uint32(0); i < m.count; i++ {
		if bits&(1<<i) != 0 && m.types[i].flags&required == required {
			return i, true
		}
	}
	return 0, false
}

func (d *device) newBuffer(elements int) (*buffer, error) {
	if elements <= 0 || elements > int(d.maxStorageRange)/4 {
		return nil, fmt.Errorf("invalid storage buffer length %d (byte limit %d)", elements, d.maxStorageRange)
	}
	b := &buffer{device: d}
	ci := bufferCreateInfo{sType: 12, size: uint64(elements) * 4, usage: 0x20} // STORAGE_BUFFER
	if err := d.create(d.vkCreateBuffer, "vkCreateBuffer", unsafe.Pointer(&ci), &b.handle); err != nil {
		return nil, err
	}
	if err := b.allocate(elements); err != nil {
		b.close()
		return nil, err
	}
	return b, nil
}

func (b *buffer) allocate(elements int) error {
	d := b.device
	var req memoryRequirements
	getBufferRequirements(d.vkGetBufferMemoryRequirements, d.handle, b.handle, &req)
	index, ok := d.memory.coherentType(req.bits)
	if !ok {
		return errors.New("no host-coherent Vulkan storage buffer memory")
	}
	ai := memoryAllocateInfo{sType: 5, size: req.size, index: index}
	if err := d.create(d.vkAllocateMemory, "vkAllocateMemory", unsafe.Pointer(&ai), &b.memory); err != nil {
		return err
	}
	if r := bindBufferMemory(d.vkBindBufferMemory, d.handle, b.handle, b.memory); r != 0 {
		return resultError("vkBindBufferMemory", r)
	}
	var ptr unsafe.Pointer
	if r := mapMemory(d.vkMapMemory, d.handle, b.memory, req.size, &ptr); r != 0 {
		return resultError("vkMapMemory", r)
	}
	b.data = unsafe.Slice((*float32)(ptr), elements)
	return nil
}

func (b *buffer) close() {
	d := b.device
	if b.data != nil {
		unmapMemory(d.vkUnmapMemory, d.handle, b.memory)
		b.data = nil
	}
	d.destroy(d.vkDestroyBuffer, b.handle)
	d.destroy(d.vkFreeMemory, b.memory)
	b.handle, b.memory = 0, 0
}
