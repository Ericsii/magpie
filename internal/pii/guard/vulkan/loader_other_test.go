//go:build !((windows || (linux && !android && cgo)) && (amd64 || arm64))

package vulkan

import "testing"

func TestProbeWithoutLoaderSupport(t *testing.T) {
	if devices, err := Probe(); err != nil || len(devices) != 0 {
		t.Fatalf("build without loader: devices %v, err %v", devices, err)
	}
}
