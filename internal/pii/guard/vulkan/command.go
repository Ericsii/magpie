//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

// A command records its dispatches once and can be submitted again with
// different data in the same buffers. Its pool owns the command buffer.
type command struct {
	device *device
	pool   uintptr
	fence  uintptr
	handle commandHandle
}

// dimensions is the shared push-constant layout. Attention needs only the
// live token count; matrix multiplication also uses the two feature widths.
type dimensions struct {
	rows, inner, cols uint32
}

type grid struct {
	pipeline *pipeline
	shape    dispatchShape
	x, y, z  uint32
	dims     dimensions
}

func (d *device) newCommand(grids ...grid) (*command, error) {
	return d.computeCommand(nil, nil, grids)
}

func (d *device) computeCommand(input, local *buffer, grids []grid) (*command, error) {
	if len(grids) == 0 {
		return nil, errors.New("empty Vulkan command")
	}
	for j, g := range grids {
		if g.pipeline.device != d || g.pipeline.handle == 0 {
			return nil, fmt.Errorf("dispatch %d is not a live pipeline on this device", j)
		}
		// Vulkan 1.0 guarantees at least 65535 groups on every axis.
		if min(g.x, g.y, g.z) == 0 || max(g.x, g.y, g.z) > 65535 {
			return nil, fmt.Errorf("dispatch %d: invalid workgroup count %dx%dx%d", j, g.x, g.y, g.z)
		}
	}
	return d.record(func(cmd commandHandle) {
		if input != nil {
			shape := grids[0].dims // first dispatch reduces the live input tensor
			copyBuffer(d.vkCmdCopyBuffer, cmd, input.handle, local.handle, &bufferCopy{size: uint64(shape.rows) * uint64(shape.inner) * 4})
			d.afterCopy(cmd)
		}
		d.dispatchGrids(cmd, grids)
	})
}

func (d *device) afterCopy(cmd commandHandle) {
	const transfer, compute, transferWrite, shaderRead = 0x1000, 0x800, 0x1000, 0x20
	pipelineBarrier(d.vkCmdPipelineBarrier, cmd, transfer, compute, &memoryBarrier{sType: 46, src: transferWrite, dst: shaderRead})
}

func (d *device) record(encode func(commandHandle)) (*command, error) {
	c := &command{device: d}
	ci := commandPoolCreateInfo{sType: 39, family: d.family}
	if err := d.create(d.vkCreateCommandPool, "vkCreateCommandPool", unsafe.Pointer(&ci), &c.pool); err != nil {
		return nil, err
	}
	fi := fenceCreateInfo{sType: 8}
	if err := d.create(d.vkCreateFence, "vkCreateFence", unsafe.Pointer(&fi), &c.fence); err != nil {
		c.close()
		return nil, err
	}
	if err := c.record(encode); err != nil {
		c.close()
		return nil, err
	}
	return c, nil
}

func (c *command) record(encode func(commandHandle)) error {
	d := c.device
	ai := commandBufferAllocateInfo{sType: 40, pool: c.pool, count: 1}
	var cmd commandHandle
	if r := allocateCommand(d.vkAllocateCommandBuffers, d.handle, &ai, &cmd); r != 0 {
		return resultError("vkAllocateCommandBuffers", r)
	}
	c.handle = cmd
	if r := beginCommand(d.vkBeginCommandBuffer, cmd, &commandBufferBeginInfo{sType: 42}); r != 0 {
		return resultError("vkBeginCommandBuffer", r)
	}
	encode(cmd)
	if r := endCommand(d.vkEndCommandBuffer, cmd); r != 0 {
		return resultError("vkEndCommandBuffer", r)
	}
	return nil
}

func (d *device) dispatchGrids(cmd commandHandle, grids []grid) {
	const (
		computeShader = 0x800
		host          = 0x4000
		shaderRead    = 0x20
		shaderWrite   = 0x40
		hostRead      = 0x2000
	)
	for j, g := range grids {
		p := g.pipeline
		bindPipeline(d.vkCmdBindPipeline, cmd, p.handle)
		set := p.set
		bindSet(d.vkCmdBindDescriptorSets, cmd, p.layout, &set)
		if g.dims.rows != 0 {
			dims := g.dims
			pushConstants(d.vkCmdPushConstants, cmd, p.layout, &dims)
		}
		dispatch(d.vkCmdDispatch, cmd, g.x, g.y, g.z)
		// Queue submission makes prior host writes visible. Publish GPU
		// writes to subsequent dispatches and, finally, to the host.
		stage := uint32(computeShader)
		barrier := memoryBarrier{sType: 46, src: shaderWrite, dst: shaderRead | shaderWrite}
		if j == len(grids)-1 {
			stage, barrier.dst = host, hostRead
		}
		pipelineBarrier(d.vkCmdPipelineBarrier, cmd, computeShader, stage, &barrier)
	}
}

func (c *command) run() error {
	d := c.device
	d.queueMu.Lock()
	defer d.queueMu.Unlock()
	if c.handle == 0 {
		return errors.New("Vulkan command is closed")
	}
	var pins runtime.Pinner
	defer pins.Unpin()
	handle := c.handle
	fence := c.fence
	pins.Pin(&handle)
	pins.Pin(&fence)
	info := submitInfo{sType: 4, count: 1, commands: &handle}
	if r := queueSubmit(d.vkQueueSubmit, d.queue, &info, fence); r != 0 {
		return resultError("vkQueueSubmit", r)
	}
	if r := waitFence(d.vkWaitForFences, d.handle, &fence); r != 0 {
		return resultError("vkWaitForFences", r)
	}
	if r := resetFence(d.vkResetFences, d.handle, &fence); r != 0 {
		return resultError("vkResetFences", r)
	}
	return nil
}

func (c *command) close() {
	d := c.device
	d.queueMu.Lock()
	defer d.queueMu.Unlock()
	d.destroy(d.vkDestroyFence, c.fence)
	d.destroy(d.vkDestroyCommandPool, c.pool)
	c.pool, c.fence, c.handle = 0, 0, 0
}
