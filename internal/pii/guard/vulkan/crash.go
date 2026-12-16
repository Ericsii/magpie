package vulkan

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// MarkCrashed runs only after a fatal trace through the Vulkan binding.
// Don't probe the suspect driver again to identify it. The device chosen
// before creating the logical device was recorded alongside the model.
func MarkCrashed(dir string) error {
	root := filepath.Join(dir, "vulkan")
	err := os.Rename(filepath.Join(root, "driver"), filepath.Join(root, "crashed"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

func checkDriver(dir string, vendor, device, version uint32) error {
	root := filepath.Join(dir, "vulkan")
	key := fmt.Sprintf("%x %x %x\n", vendor, device, version)
	crashed, err := os.ReadFile(filepath.Join(root, "crashed"))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("Vulkan: cannot read the driver crash record: %w", err)
	}
	if string(crashed) == key {
		return errors.New("this Vulkan driver crashed before; update it to use the GPU again")
	}
	path := filepath.Join(root, "driver")
	if current, err := os.ReadFile(path); err == nil && string(current) == key {
		return nil
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, []byte(key), 0o600)
}
