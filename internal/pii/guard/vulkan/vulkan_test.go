package vulkan

import "testing"

func TestComputeGPU(t *testing.T) {
	for _, tc := range []struct {
		d    Device
		want bool
	}{
		{Device{Type: 4, ComputeQueue: 0}, false}, // software Vulkan
		{Device{Type: 2, ComputeQueue: -1}, false},
		{Device{Type: 1, ComputeQueue: 0}, true},
		{Device{Type: 2, ComputeQueue: 1}, true},
		{Device{Type: 3, ComputeQueue: 0}, true},
	} {
		if tc.d.ComputeGPU() != tc.want {
			t.Errorf("type %d, family %d: want compute GPU = %t", tc.d.Type, tc.d.ComputeQueue, tc.want)
		}
	}
}
