//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"bytes"
	_ "embed"
	"testing"
	"unsafe"
)

//go:embed shader/add.spv
var addShader []byte

// TestVulkanCompute exercises the real driver, never a CPU substitution.
// Run with -v -count=1 -run '^TestVulkanCompute$' to see each GPU tested.
func TestVulkanCompute(t *testing.T) {
	withComputeGPU(t, testVectorAdd)
}

func withComputeGPU(t *testing.T, run func(*testing.T, *device)) {
	t.Helper()
	withGPU(t, false, run)
}

func withGPU(t *testing.T, cooperative bool, run func(*testing.T, *device)) {
	t.Helper()
	vk, err := openVulkan(loaderName)
	if err != nil {
		t.Fatal(err)
	}
	if vk == nil {
		t.Skip("no Vulkan loader")
	}
	defer vk.close()
	inst, err := vk.createInstance()
	if err != nil {
		t.Fatal(err)
	}
	if inst == nil {
		t.Skip("no compatible Vulkan driver")
	}
	defer inst.close()
	devices, err := inst.physicalDevices()
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, pd := range devices {
		props := inst.properties(pd)
		family := computeQueue(inst.queueFamilies(pd))
		candidate := Device{Type: props.deviceType, ComputeQueue: family}
		if !candidate.ComputeGPU() {
			continue
		}
		var tile MatrixTile
		if cooperative {
			tile = inst.cooperativeTile(pd, props.apiVersion)
			if tile.M == 0 {
				continue
			}
		}
		found = true
		name, _, _ := bytes.Cut(props.name[:], []byte{0})
		t.Run(string(name), func(t *testing.T) {
			d, err := inst.createDevice(pd, uint32(family), tile)
			if err != nil {
				t.Fatal(err)
			}
			defer d.close()
			run(t, d)
		})
	}
	if !found {
		if cooperative {
			t.Skip("no compatible VK_KHR_cooperative_matrix FP16/FP32 tile")
		}
		t.Skip("no hardware Vulkan compute queue")
	}
}

func testVectorAdd(t *testing.T, d *device) {
	t.Helper()
	// One live lane in the final group exercises the shader's length guard.
	const n = 1025
	const groups = (n + 63) / 64
	var buffers [4]*buffer
	for i := range buffers {
		b, err := d.newBuffer(n, storageUsage, mapped)
		if err != nil {
			t.Fatal(err)
		}
		defer b.close()
		buffers[i] = b
	}
	a, b, sum, out := buffers[0], buffers[1], buffers[2], buffers[3]
	first, err := d.newPipeline(addShader, a, b, sum)
	if err != nil {
		t.Fatal(err)
	}
	defer first.close()
	second, err := d.newPipeline(addShader, sum, b, out)
	if err != nil {
		t.Fatal(err)
	}
	defer second.close()
	cmd, err := d.newCommand(grid{pipeline: first, x: groups, y: 1, z: 1}, grid{pipeline: second, x: groups, y: 1, z: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer cmd.close()
	for pass := range 2 {
		for j := range n {
			a.data[j] = float32(j-512)/4 + float32(pass)*64
			b.data[j] = float32(j%13-6)/8 - float32(pass)
		}
		if err := cmd.run(); err != nil {
			t.Fatal(err)
		}
		for j := range n {
			want := float32(j-512)/4 + float32(pass)*64
			right := float32(j%13-6)/8 - float32(pass)
			if sum.data[j] != want+right || out.data[j] != want+2*right {
				t.Fatalf("pass %d lane %d: got (%g, %g), want (%g, %g)", pass, j, sum.data[j], out.data[j], want+right, want+2*right)
			}
		}
	}
	t.Logf("queue family %d: verified %d FP32 elements, %d groups, two dependent dispatches, two submissions", d.family, n, groups)
	cmd.close()
	if err := cmd.run(); err == nil {
		t.Fatal("closed command was submitted")
	}
}

func TestCoherentStorageMemory(t *testing.T) {
	var m memoryProperties
	m.count = 4
	m.types[0].flags = 6 // coherent but incompatible with this buffer
	m.types[1].flags = 2 // host-visible only
	m.types[2].flags = 1 // device-local only
	m.types[3].flags = 7 // compatible and coherent
	if _, ok := m.memoryType(0b0110, mapped); ok {
		t.Fatal("selected incompatible or non-coherent memory")
	}
	if i, ok := m.memoryType(0b1110, mapped); !ok || i != 3 {
		t.Fatalf("memory type %d, ok %v, want 3", i, ok)
	}
}

func TestDeviceLocalStorageMemory(t *testing.T) {
	var m memoryProperties
	m.count = 3
	m.types[0].flags = mapped
	m.types[1].flags = deviceLocal | mapped
	m.types[2].flags = deviceLocal
	if i, ok := m.memoryType(0b111, deviceLocal); !ok || i != 2 {
		t.Fatalf("expected private VRAM, got %d, ok %v", i, ok)
	}
	if i, ok := m.memoryType(0b011, deviceLocal); !ok || i != 1 {
		t.Fatalf("expected unified memory, got %d, ok %v", i, ok)
	}
	if _, ok := m.memoryType(0b001, deviceLocal); ok {
		t.Fatal("host-only memory used for device storage")
	}
}

func TestDeviceLocalUpload(t *testing.T) {
	withComputeGPU(t, func(t *testing.T, d *device) {
		const n = 64
		stage, err := d.newBuffer(2*n, transferSrc, mapped)
		if err != nil {
			t.Fatal(err)
		}
		defer stage.close()
		m := &Model{d: d}
		defer func() {
			for _, buf := range m.buffers {
				buf.close()
			}
		}()
		b := builder{m: m, staging: stage}
		var weights [3]*buffer
		for i := range weights {
			x := make([]float32, n)
			for j := range x {
				x[j] = float32(i*n + j)
			}
			weights[i] = b.vector(x, n)
		}
		b.flush()
		sum := b.scratch(n)
		out := b.alloc(n, storageUsage, mapped)
		if b.err != nil {
			t.Fatal(b.err)
		}
		for _, buf := range m.buffers {
			if buf != out && buf.data != nil {
				t.Fatal("mapped device storage")
			}
		}
		p, err := d.newPipeline(addShader, weights[0], weights[1], sum)
		if err != nil {
			t.Fatal(err)
		}
		defer p.close()
		q, err := d.newPipeline(addShader, sum, weights[2], out)
		if err != nil {
			t.Fatal(err)
		}
		defer q.close()
		cmd, err := d.newCommand(grid{pipeline: p, x: 1, y: 1, z: 1}, grid{pipeline: q, x: 1, y: 1, z: 1})
		if err != nil {
			t.Fatal(err)
		}
		defer cmd.close()
		if err := cmd.run(); err != nil {
			t.Fatal(err)
		}
		for j, v := range out.data {
			if want := float32(3*n + 3*j); v != want {
				t.Fatalf("element %d: got %v, want %v", j, v, want)
			}
		}
	})
}

func TestComputeLayouts(t *testing.T) {
	// 64-bit Vulkan core ABI; incorrect sizes can corrupt memory when a
	// driver writes the complete struct or reads a descriptor array.
	for _, tc := range []struct {
		name      string
		got, want uintptr
	}{
		{"VkPhysicalDeviceMemoryProperties", unsafe.Sizeof(memoryProperties{}), 520},
		{"VkDeviceQueueCreateInfo", unsafe.Sizeof(deviceQueueCreateInfo{}), 40},
		{"VkDeviceCreateInfo", unsafe.Sizeof(deviceCreateInfo{}), 72},
		{"VkBufferCopy", unsafe.Sizeof(bufferCopy{}), 24},
		{"VkBufferCreateInfo", unsafe.Sizeof(bufferCreateInfo{}), 56},
		{"VkMemoryRequirements", unsafe.Sizeof(memoryRequirements{}), 24},
		{"VkMemoryAllocateInfo", unsafe.Sizeof(memoryAllocateInfo{}), 32},
		{"VkShaderModuleCreateInfo", unsafe.Sizeof(shaderModuleCreateInfo{}), 40},
		{"VkComputePipelineCreateInfo", unsafe.Sizeof(computePipelineCreateInfo{}), 96},
		{"VkPipelineLayoutCreateInfo", unsafe.Sizeof(pipelineLayoutCreateInfo{}), 48},
		{"VkPushConstantRange", unsafe.Sizeof(pushConstantRange{}), 12},
		{"VkDescriptorSetLayoutBinding", unsafe.Sizeof(descriptorBinding{}), 24},
		{"VkDescriptorSetLayoutCreateInfo", unsafe.Sizeof(descriptorLayoutCreateInfo{}), 32},
		{"VkDescriptorPoolCreateInfo", unsafe.Sizeof(descriptorPoolCreateInfo{}), 40},
		{"VkDescriptorSetAllocateInfo", unsafe.Sizeof(descriptorSetAllocateInfo{}), 40},
		{"VkDescriptorBufferInfo", unsafe.Sizeof(descriptorBufferInfo{}), 24},
		{"VkWriteDescriptorSet", unsafe.Sizeof(writeDescriptorSet{}), 64},
		{"VkCommandPoolCreateInfo", unsafe.Sizeof(commandPoolCreateInfo{}), 24},
		{"VkCommandBufferAllocateInfo", unsafe.Sizeof(commandBufferAllocateInfo{}), 32},
		{"VkCommandBufferBeginInfo", unsafe.Sizeof(commandBufferBeginInfo{}), 32},
		{"VkMemoryBarrier", unsafe.Sizeof(memoryBarrier{}), 24},
		{"VkSubmitInfo", unsafe.Sizeof(submitInfo{}), 72},
	} {
		if tc.got != tc.want {
			t.Errorf("%s size %d, want %d", tc.name, tc.got, tc.want)
		}
	}
}
