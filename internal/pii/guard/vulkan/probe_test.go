//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import (
	"runtime"
	"testing"
	"unsafe"
)

// Run with -v -count=1 -run '^TestVulkanProbe$' to query the local driver
// rather than a cached test result. No model or display server is needed.
func TestVulkanProbe(t *testing.T) {
	t.Logf("%s/%s: %s", runtime.GOOS, runtime.GOARCH, loaderName)
	devices, err := Probe()
	if err != nil {
		t.Fatal(err)
	}
	if len(devices) == 0 {
		lib := openLib(loaderName)
		if lib == 0 {
			t.Skip("Vulkan loader unavailable")
		}
		lib.close()
		t.Skip("Vulkan loader found, no physical devices or compatible driver")
	}
	kinds := [...]string{"other", "integrated GPU", "discrete GPU", "virtual GPU", "CPU"}
	gpus := 0
	for i, d := range devices {
		kind := "unknown"
		if d.Type < uint32(len(kinds)) {
			kind = kinds[d.Type]
		}
		v := d.APIVersion
		t.Logf("[%d] %s (%s), Vulkan %d.%d.%d, driver %#x, vendor %#04x, device %#04x, compute family %d",
			i, d.Name, kind, v>>22&0x7f, v>>12&0x3ff, v&0xfff, d.DriverVersion, d.VendorID, d.DeviceID, d.ComputeQueue)
		if d.Name == "" || v == 0 {
			t.Fatalf("invalid VkPhysicalDeviceProperties for device %d", i)
		}
		if d.ComputeGPU() {
			t.Logf("VK_KHR_cooperative_matrix FP16/FP32 tile (zero = generic): %+v", d.Cooperative)
			gpus++
		}
	}
	if gpus == 0 {
		t.Skip("Vulkan present, but no GPU exposes a compute queue")
	}
	t.Logf("%d compute GPU(s) among %d Vulkan device(s)", gpus, len(devices))
}

func TestMissingLoader(t *testing.T) {
	devices, err := probe("magpie-no-such-vulkan-loader")
	if err != nil || len(devices) != 0 {
		t.Fatalf("missing loader: devices %v, err %v", devices, err)
	}
}

func TestLoaderWithoutVulkanSymbols(t *testing.T) {
	name := "libc.so.6"
	if runtime.GOOS == "windows" {
		name = "kernel32.dll"
	}
	lib := openLib(name)
	if lib == 0 {
		t.Skipf("%s not installed", name)
	}
	lib.close()
	if devices, err := probe(name); err == nil || len(devices) != 0 {
		t.Fatalf("library without vkCreateInstance: devices %v, err %v", devices, err)
	}
}

func TestComputeQueue(t *testing.T) {
	queues := []queueFamilyProperties{{flags: 1, count: 1}, {flags: 2}, {flags: 3, count: 1}}
	if got := computeQueue(queues[:2]); got != -1 {
		t.Fatalf("graphics-only and empty families: got %d", got)
	}
	if got := computeQueue(queues); got != 2 {
		t.Fatalf("compute family %d, want 2", got)
	}
}

// Sizes and offsets from vulkan_core.h on 64-bit Linux and Windows.
func TestVulkanLayouts(t *testing.T) {
	var ci instanceCreateInfo
	var p physicalDeviceProperties
	var q queueFamilyProperties
	for _, field := range []struct {
		name      string
		got, want uintptr
	}{
		{"VkInstanceCreateInfo", unsafe.Sizeof(ci), 64},
		{"pApplicationInfo", unsafe.Offsetof(ci.application), 24},
		{"VkPhysicalDeviceProperties", unsafe.Sizeof(p), 824},
		{"deviceName", unsafe.Offsetof(p.name), 20},
		{"VkQueueFamilyProperties", unsafe.Sizeof(q), 24},
		{"queueCount", unsafe.Offsetof(q.count), 4},
	} {
		if field.got != field.want {
			t.Errorf("%s: got %d, want %d", field.name, field.got, field.want)
		}
	}
}
