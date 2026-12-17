package vulkan

import (
	"errors"
	"slices"
	"testing"
)

func TestSelectGPU(t *testing.T) {
	i, d := Device{Type: 1}, Device{Type: 2}
	failed := errors.New("device unavailable")
	for _, tc := range []struct {
		name    string
		devices []Device
		success int
		order   []int
	}{
		{"integrated first", []Device{i, d}, 1, []int{1}},
		{"discrete first", []Device{d, i}, 0, []int{0}},
		{"next discrete", []Device{i, d, d}, 2, []int{1, 2}},
		{"integrated fallback", []Device{i, d, d}, 0, []int{1, 2, 0}},
		{"no compute queue", []Device{{Type: 2, ComputeQueue: -1}, i}, 1, []int{1}},
		{"all failed", []Device{i, d}, -1, []int{1, 0}},
		{"no hardware", []Device{{Type: 3}, {Type: 4}, {}}, -1, nil},
		{"empty", nil, -1, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var order []int
			ok, err := selectGPU(tc.devices, func(idx int) error {
				order = append(order, idx)
				if idx == tc.success {
					return nil
				}
				return failed
			})
			var wantErr error
			if tc.success < 0 && len(tc.order) > 0 {
				wantErr = failed
			}
			if !slices.Equal(order, tc.order) || ok != (tc.success >= 0) || err != wantErr {
				t.Fatalf("attempts %v, selected %t, error %v; want %v, index %d, error %v", order, ok, err, tc.order, tc.success, wantErr)
			}
		})
	}
}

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
