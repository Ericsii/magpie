//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

const (
	storageBuffer = 7    // VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
	computeStage  = 0x20 // VK_SHADER_STAGE_COMPUTE_BIT
)

// A pipeline binds one storage buffer per binding of set 0, in argument
// order. The caller keeps the buffers alive until all commands finish.
type pipeline struct {
	device               *device
	handle, layout       uintptr
	setLayout, pool, set uintptr
	borrowed             bool // another binding owns the shared pipeline and layouts
}

func (d *device) newPipeline(code []byte, buffers ...*buffer) (*pipeline, error) {
	return d.bindPipeline(nil, code, false, buffers...)
}

// Each layer needs its own descriptor set, not another shader compilation.
func (d *device) bindPipeline(shared *pipeline, code []byte, cooperative bool, buffers ...*buffer) (*pipeline, error) {
	if len(code) < 20 || len(code)%4 != 0 || binary.LittleEndian.Uint32(code) != 0x07230203 {
		return nil, errors.New("invalid SPIR-V header or length")
	}
	if len(buffers) == 0 {
		return nil, errors.New("compute pipeline needs storage buffers")
	}
	for i, b := range buffers {
		if b.device != d || b.handle == 0 {
			return nil, fmt.Errorf("binding %d is not a live buffer on this device", i)
		}
	}
	p := &pipeline{device: d}
	if shared != nil {
		p.borrowed = true
		p.handle, p.layout, p.setLayout = shared.handle, shared.layout, shared.setLayout
	} else if err := p.createLayouts(uint32(len(buffers))); err != nil {
		p.close()
		return nil, err
	} else if err := p.compile(code, cooperative); err != nil {
		p.close()
		return nil, err
	}
	if err := p.bindBuffers(buffers); err != nil {
		p.close()
		return nil, err
	}
	return p, nil
}

func (p *pipeline) createLayouts(n uint32) error {
	d := p.device
	var pins runtime.Pinner
	defer pins.Unpin()
	bindings := make([]descriptorBinding, n)
	for i := range bindings {
		bindings[i] = descriptorBinding{binding: uint32(i), kind: storageBuffer, count: 1, stages: computeStage}
	}
	pins.Pin(&bindings[0])
	ci := descriptorLayoutCreateInfo{sType: 32, count: n, bindings: &bindings[0]}
	if err := d.create(d.vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout", unsafe.Pointer(&ci), &p.setLayout); err != nil {
		return err
	}
	layout := p.setLayout
	pins.Pin(&layout)
	r := pushConstantRange{stages: computeStage, size: uint32(unsafe.Sizeof(dimensions{}))}
	pins.Pin(&r)
	li := pipelineLayoutCreateInfo{sType: 30, count: 1, layouts: &layout, pushCount: 1, pushRanges: &r}
	return d.create(d.vkCreatePipelineLayout, "vkCreatePipelineLayout", unsafe.Pointer(&li), &p.layout)
}

func (p *pipeline) bindBuffers(buffers []*buffer) error {
	d := p.device
	var pins runtime.Pinner
	defer pins.Unpin()
	layout := p.setLayout
	pins.Pin(&layout)
	n := uint32(len(buffers))
	size := descriptorPoolSize{kind: storageBuffer, count: n}
	pins.Pin(&size)
	pi := descriptorPoolCreateInfo{sType: 33, maxSets: 1, count: 1, sizes: &size}
	if err := d.create(d.vkCreateDescriptorPool, "vkCreateDescriptorPool", unsafe.Pointer(&pi), &p.pool); err != nil {
		return err
	}
	ai := descriptorSetAllocateInfo{sType: 34, pool: p.pool, count: 1, layouts: &layout}
	var set uintptr
	if r := allocateSet(d.vkAllocateDescriptorSets, d.handle, &ai, &set); r != 0 {
		return resultError("vkAllocateDescriptorSets", r)
	}
	p.set = set
	infos := make([]descriptorBufferInfo, n)
	pins.Pin(&infos[0])
	writes := make([]writeDescriptorSet, n)
	for i, b := range buffers {
		infos[i] = descriptorBufferInfo{buffer: b.handle, size: uint64(b.elements) * 4}
		writes[i] = writeDescriptorSet{sType: 35, set: set, binding: uint32(i), count: 1, kind: storageBuffer, buffers: &infos[i]}
	}
	updateSets(d.vkUpdateDescriptorSets, d.handle, n, &writes[0])
	return nil
}

func (p *pipeline) compile(code []byte, cooperative bool) error {
	d := p.device
	var pins runtime.Pinner
	defer pins.Unpin()
	// A byte slice need not meet VkShaderModuleCreateInfo's word alignment.
	if uintptr(unsafe.Pointer(&code[0]))%4 != 0 {
		aligned := make([]byte, len(code))
		copy(aligned, code)
		code = aligned
	}
	pins.Pin(&code[0])
	ci := shaderModuleCreateInfo{sType: 16, size: uintptr(len(code)), code: (*uint32)(unsafe.Pointer(&code[0]))}
	var module uintptr
	if err := d.create(d.vkCreateShaderModule, "vkCreateShaderModule", unsafe.Pointer(&ci), &module); err != nil {
		return err
	}
	defer d.destroy(d.vkDestroyShaderModule, module)
	entry := [...]byte{'m', 'a', 'i', 'n', 0}
	pins.Pin(&entry[0])
	info := computePipelineCreateInfo{
		sType: 29, layout: p.layout, baseIndex: -1,
		stage: shaderStageInfo{sType: 18, stage: computeStage, module: module, name: &entry[0]},
	}
	if cooperative {
		// The shader uses one full subgroup, not a fixed vendor warp size.
		tile := d.tile
		entries := [4]specializationEntry{{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}}
		pins.Pin(&tile)
		pins.Pin(&entries[0])
		spec := &specializationInfo{4, &entries[0], unsafe.Sizeof(tile), &tile}
		pins.Pin(spec)
		info.stage.flags = 2 // VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
		info.stage.specialization = spec
	}
	var handle uintptr
	if r := createPipeline(d.vkCreateComputePipelines, d.handle, &info, &handle); r != 0 {
		return resultError("vkCreateComputePipelines", r)
	}
	p.handle = handle
	return nil
}

func (p *pipeline) close() {
	d := p.device
	d.destroy(d.vkDestroyDescriptorPool, p.pool) // frees the descriptor set
	if !p.borrowed {
		d.destroy(d.vkDestroyPipeline, p.handle)
		d.destroy(d.vkDestroyPipelineLayout, p.layout)
		d.destroy(d.vkDestroyDescriptorSetLayout, p.setLayout)
	}
	p.handle, p.layout, p.pool, p.setLayout, p.set = 0, 0, 0, 0, 0
}
