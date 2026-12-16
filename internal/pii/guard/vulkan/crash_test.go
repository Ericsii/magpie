package vulkan

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCrashedDriverIsSkipped(t *testing.T) {
	dir := t.TempDir()
	if err := MarkCrashed(dir); err != nil {
		t.Fatal(err)
	}
	if err := checkDriver(dir, 1, 2, 3); err != nil {
		t.Fatal(err)
	}
	if err := MarkCrashed(dir); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		vendor, device, version uint32
		blocked                 bool
	}{
		{1, 2, 3, true}, {1, 2, 4, false}, {1, 3, 3, false}, {2, 2, 3, false}, {1, 2, 3, true},
	} {
		if err := checkDriver(dir, tc.vendor, tc.device, tc.version); (err != nil) != tc.blocked {
			t.Errorf("driver %+v: %v", tc, err)
		}
	}
}

func TestUnreadableCrashRecordSkipsDevice(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "vulkan", "crashed"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := checkDriver(dir, 1, 2, 3); err == nil {
		t.Fatal("an unreadable crash record allowed the driver")
	}
}
