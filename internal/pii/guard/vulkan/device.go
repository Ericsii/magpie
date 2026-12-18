//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// A device owns one compute queue. The caller closes commands, pipelines
// and buffers before closing the device, then closes its parent instance.
type device struct {
	handle          deviceHandle
	family          uint32
	queue           queueHandle
	queueMu         sync.Mutex // Vulkan requires external synchronization of the queue.
	memory          memoryProperties
	maxStorageRange uint32
	tile            MatrixTile
	deviceDispatch
}

type deviceDispatch struct {
	vkDestroyDevice, vkGetDeviceQueue                                               uintptr
	vkCreateBuffer, vkDestroyBuffer, vkGetBufferMemoryRequirements                  uintptr
	vkAllocateMemory, vkFreeMemory, vkBindBufferMemory, vkMapMemory, vkUnmapMemory  uintptr
	vkCreateShaderModule, vkDestroyShaderModule                                     uintptr
	vkCreateDescriptorSetLayout, vkDestroyDescriptorSetLayout                       uintptr
	vkCreateDescriptorPool, vkDestroyDescriptorPool                                 uintptr
	vkAllocateDescriptorSets, vkUpdateDescriptorSets                                uintptr
	vkCreatePipelineLayout, vkDestroyPipelineLayout                                 uintptr
	vkCreateComputePipelines, vkDestroyPipeline                                     uintptr
	vkCreateCommandPool, vkDestroyCommandPool, vkAllocateCommandBuffers             uintptr
	vkBeginCommandBuffer, vkEndCommandBuffer                                        uintptr
	vkCmdBindPipeline, vkCmdBindDescriptorSets, vkCmdDispatch, vkCmdPipelineBarrier uintptr
	vkCmdPushConstants, vkCmdCopyBuffer                                             uintptr
	vkQueueSubmit, vkQueueWaitIdle                                                  uintptr
	vkCreateFence, vkDestroyFence, vkWaitForFences, vkResetFences                   uintptr
}

func (i *instance) createDevice(pd physicalDevice, family uint32, tile MatrixTile) (*device, error) {
	var pins runtime.Pinner
	defer pins.Unpin()
	priority := float32(1)
	pins.Pin(&priority)
	q := deviceQueueCreateInfo{sType: 2, family: family, count: 1, priorities: &priority}
	pins.Pin(&q)
	ci := deviceCreateInfo{sType: 3, queueCount: 1, queues: &q}
	props := i.properties(pd)
	if tile.M != 0 {
		ci.enableCooperative(&pins, min(i.apiVersion, props.apiVersion))
	}
	d := &device{family: family, tile: tile, maxStorageRange: props.limits.maxStorageBufferRange}
	getMemoryProperties(i.vkGetPhysicalDeviceMemoryProperties, pd, &d.memory)
	if r := createDevice(i.vkCreateDevice, pd, &ci, &d.handle); r != 0 {
		return nil, resultError("vkCreateDevice", r)
	}
	if err := d.bind(i.vkGetDeviceProcAddr); err != nil {
		destroyDevice(i.vkDestroyDevice, d.handle)
		return nil, err
	}
	getDeviceQueue(d.vkGetDeviceQueue, d.handle, family, &d.queue)
	return d, nil
}

func (d *device) bind(proc uintptr) error {
	for _, cmd := range []struct {
		name string
		addr *uintptr
	}{
		{"vkDestroyDevice", &d.vkDestroyDevice},
		{"vkGetDeviceQueue", &d.vkGetDeviceQueue},
		{"vkCreateBuffer", &d.vkCreateBuffer},
		{"vkDestroyBuffer", &d.vkDestroyBuffer},
		{"vkGetBufferMemoryRequirements", &d.vkGetBufferMemoryRequirements},
		{"vkAllocateMemory", &d.vkAllocateMemory},
		{"vkFreeMemory", &d.vkFreeMemory},
		{"vkBindBufferMemory", &d.vkBindBufferMemory},
		{"vkMapMemory", &d.vkMapMemory},
		{"vkUnmapMemory", &d.vkUnmapMemory},
		{"vkCreateShaderModule", &d.vkCreateShaderModule},
		{"vkDestroyShaderModule", &d.vkDestroyShaderModule},
		{"vkCreateDescriptorSetLayout", &d.vkCreateDescriptorSetLayout},
		{"vkDestroyDescriptorSetLayout", &d.vkDestroyDescriptorSetLayout},
		{"vkCreateDescriptorPool", &d.vkCreateDescriptorPool},
		{"vkDestroyDescriptorPool", &d.vkDestroyDescriptorPool},
		{"vkAllocateDescriptorSets", &d.vkAllocateDescriptorSets},
		{"vkUpdateDescriptorSets", &d.vkUpdateDescriptorSets},
		{"vkCreatePipelineLayout", &d.vkCreatePipelineLayout},
		{"vkDestroyPipelineLayout", &d.vkDestroyPipelineLayout},
		{"vkCreateComputePipelines", &d.vkCreateComputePipelines},
		{"vkDestroyPipeline", &d.vkDestroyPipeline},
		{"vkCreateCommandPool", &d.vkCreateCommandPool},
		{"vkDestroyCommandPool", &d.vkDestroyCommandPool},
		{"vkAllocateCommandBuffers", &d.vkAllocateCommandBuffers},
		{"vkBeginCommandBuffer", &d.vkBeginCommandBuffer},
		{"vkEndCommandBuffer", &d.vkEndCommandBuffer},
		{"vkCmdBindPipeline", &d.vkCmdBindPipeline},
		{"vkCmdBindDescriptorSets", &d.vkCmdBindDescriptorSets},
		{"vkCmdPushConstants", &d.vkCmdPushConstants},
		{"vkCmdCopyBuffer", &d.vkCmdCopyBuffer},
		{"vkCmdDispatch", &d.vkCmdDispatch},
		{"vkCmdPipelineBarrier", &d.vkCmdPipelineBarrier},
		{"vkQueueSubmit", &d.vkQueueSubmit},
		{"vkQueueWaitIdle", &d.vkQueueWaitIdle},
		{"vkCreateFence", &d.vkCreateFence},
		{"vkDestroyFence", &d.vkDestroyFence},
		{"vkWaitForFences", &d.vkWaitForFences},
		{"vkResetFences", &d.vkResetFences},
	} {
		*cmd.addr = getDeviceProcAddr(proc, d.handle, cmd.name)
		if *cmd.addr == 0 {
			return fmt.Errorf("Vulkan device has no %s", cmd.name)
		}
	}
	return nil
}

func (d *device) close() { destroyDevice(d.vkDestroyDevice, d.handle) }

var errDeviceLost = errors.New("VK_ERROR_DEVICE_LOST")

func resultError(op string, r int32) error {
	if r == -4 {
		return fmt.Errorf("%s: %w", op, errDeviceLost)
	}
	return fmt.Errorf("%s: VkResult %d", op, r)
}

// The core vkCreate* calls below share the same signature and use the
// default allocator. Don't publish an undefined output handle on error.
func (d *device) create(fn uintptr, op string, info unsafe.Pointer, dst *uintptr) error {
	var handle uintptr
	if r := createObject(fn, d.handle, info, &handle); r != 0 {
		return resultError(op, r)
	}
	*dst = handle
	return nil
}

func (d *device) destroy(fn, handle uintptr) {
	if handle != 0 {
		destroyObject(fn, d.handle, handle)
	}
}
