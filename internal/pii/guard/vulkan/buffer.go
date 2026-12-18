//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"fmt"
	"unsafe"
)

const (
	deviceLocal  = 1
	hostVisible  = 2
	hostCoherent = 4
	hostCached   = 8
	mapped       = hostVisible | hostCoherent

	transferSrc  = 1
	transferDst  = 2
	storageUsage = 0x20
)

// Only host buffers have data. Descriptors use the logical length, not
// the size of the mapping or the driver's padded memory allocation.
type buffer struct {
	device         *device
	handle, memory uintptr
	elements       int
	data           []float32
}

func (m *memoryProperties) memoryType(bits, required uint32) (uint32, bool) {
	// Prefer private VRAM for device-local buffers, and cached system RAM
	// for host-visible buffers so CPU reads/writes avoid write-combined stalls.
	var fallback uint32
	found := false
	for i := uint32(0); i < m.count; i++ {
		flags := m.types[i].flags
		if bits&(1<<i) == 0 || flags&required != required {
			continue
		}
		if required == deviceLocal {
			if flags&hostVisible == 0 {
				return i, true
			}
		} else if required&hostVisible != 0 {
			if flags&hostCached != 0 {
				return i, true
			}
		} else {
			return i, true
		}
		if !found {
			fallback, found = i, true
		}
	}
	return fallback, found
}

func (d *device) newBuffer(elements int, usage, required uint32) (*buffer, error) {
	if elements <= 0 || elements > int(d.maxStorageRange)/4 {
		return nil, fmt.Errorf("invalid storage buffer length %d (byte limit %d)", elements, d.maxStorageRange)
	}
	b := &buffer{device: d, elements: elements}
	ci := bufferCreateInfo{sType: 12, size: uint64(elements) * 4, usage: usage}
	if err := d.create(d.vkCreateBuffer, "vkCreateBuffer", unsafe.Pointer(&ci), &b.handle); err != nil {
		return nil, err
	}
	if err := b.allocate(required); err != nil {
		b.close()
		return nil, err
	}
	return b, nil
}

func (b *buffer) allocate(required uint32) error {
	d := b.device
	var req memoryRequirements
	getBufferRequirements(d.vkGetBufferMemoryRequirements, d.handle, b.handle, &req)
	index, ok := d.memory.memoryType(req.bits, required)
	if !ok {
		return fmt.Errorf("no compatible Vulkan buffer memory with flags %#x", required)
	}
	ai := memoryAllocateInfo{sType: 5, size: req.size, index: index}
	if err := d.create(d.vkAllocateMemory, "vkAllocateMemory", unsafe.Pointer(&ai), &b.memory); err != nil {
		return err
	}
	if r := bindBufferMemory(d.vkBindBufferMemory, d.handle, b.handle, b.memory); r != 0 {
		return resultError("vkBindBufferMemory", r)
	}
	if required&hostVisible == 0 {
		return nil
	}
	var ptr unsafe.Pointer
	if r := mapMemory(d.vkMapMemory, d.handle, b.memory, req.size, &ptr); r != 0 {
		return resultError("vkMapMemory", r)
	}
	b.data = unsafe.Slice((*float32)(ptr), b.elements)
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
