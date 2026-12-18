//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

// The generic compute path uses core Vulkan 1.0 and one queue. All
// handles are 64 bits on the architectures supported by the loader.
type deviceHandle uintptr
type queueHandle uintptr
type commandHandle uintptr

type deviceQueueCreateInfo struct {
	sType                uint32
	next                 uintptr
	flags, family, count uint32
	priorities           *float32
}

type deviceCreateInfo struct {
	sType             uint32
	next              *matrixFeatures
	flags, queueCount uint32
	queues            *deviceQueueCreateInfo
	layerCount        uint32
	layers            uintptr
	extensionCount    uint32
	extensions        **byte
	features          uintptr
}

type memoryProperties struct {
	count     uint32
	types     [32]struct{ flags, heap uint32 }
	heapCount uint32
	heaps     [16]struct {
		size  uint64
		flags uint32
	}
}

type bufferCopy struct {
	srcOffset, dstOffset, size uint64
}

type bufferCreateInfo struct {
	sType                      uint32
	next                       uintptr
	flags                      uint32
	size                       uint64
	usage, sharing, queueCount uint32
	queues                     uintptr
}

type memoryRequirements struct {
	size, alignment uint64
	bits            uint32
}

type memoryAllocateInfo struct {
	sType uint32
	next  uintptr
	size  uint64
	index uint32
}

type shaderModuleCreateInfo struct {
	sType uint32
	next  uintptr
	flags uint32
	size  uintptr
	code  *uint32
}

type shaderStageInfo struct {
	sType          uint32
	next           uintptr
	flags, stage   uint32
	module         uintptr
	name           *byte
	specialization *specializationInfo
}

type specializationEntry struct {
	id, offset uint32
	size       uintptr
}

type specializationInfo struct {
	count   uint32
	entries *specializationEntry
	size    uintptr
	data    *MatrixTile
}

type computePipelineCreateInfo struct {
	sType        uint32
	next         uintptr
	flags        uint32
	stage        shaderStageInfo
	layout, base uintptr
	baseIndex    int32
}

type pushConstantRange struct {
	stages, offset, size uint32
}

type pipelineLayoutCreateInfo struct {
	sType        uint32
	next         uintptr
	flags, count uint32
	layouts      *uintptr
	pushCount    uint32
	pushRanges   *pushConstantRange
}

type descriptorBinding struct {
	binding, kind, count, stages uint32
	sampler                      uintptr
}

type descriptorLayoutCreateInfo struct {
	sType        uint32
	next         uintptr
	flags, count uint32
	bindings     *descriptorBinding
}

type descriptorPoolSize struct{ kind, count uint32 }

type descriptorPoolCreateInfo struct {
	sType                 uint32
	next                  uintptr
	flags, maxSets, count uint32
	sizes                 *descriptorPoolSize
}

type descriptorSetAllocateInfo struct {
	sType      uint32
	next, pool uintptr
	count      uint32
	layouts    *uintptr
}

type descriptorBufferInfo struct {
	buffer       uintptr
	offset, size uint64
}

type writeDescriptorSet struct {
	sType                         uint32
	next, set                     uintptr
	binding, element, count, kind uint32
	images                        uintptr
	buffers                       *descriptorBufferInfo
	views                         uintptr
}

type commandPoolCreateInfo struct {
	sType         uint32
	next          uintptr
	flags, family uint32
}

type commandBufferAllocateInfo struct {
	sType        uint32
	next, pool   uintptr
	level, count uint32
}

type commandBufferBeginInfo struct {
	sType       uint32
	next        uintptr
	flags       uint32
	inheritance uintptr
}

type memoryBarrier struct {
	sType    uint32
	next     uintptr
	src, dst uint32
}

type submitInfo struct {
	sType         uint32
	next          uintptr
	waitCount     uint32
	waits, stages uintptr
	count         uint32
	commands      *commandHandle
	signalCount   uint32
	signals       uintptr
}

type fenceCreateInfo struct {
	sType uint32
	next  uintptr
	flags uint32
}
