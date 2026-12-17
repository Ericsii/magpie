//go:build (windows || (linux && !android && cgo)) && (amd64 || arm64)

package vulkan

import "bytes"

// Probe lists the devices visible to the system loader, including software
// devices. An absent loader or no installed driver yields an empty list.
func Probe() ([]Device, error) {
	return probe(loaderName)
}

func probe(name string) ([]Device, error) {
	vk, err := openVulkan(name)
	if err != nil || vk == nil {
		return nil, err
	}
	defer vk.close()

	inst, err := vk.createInstance()
	if err != nil || inst == nil {
		return nil, err
	}
	defer inst.close()

	handles, err := inst.physicalDevices()
	if err != nil || len(handles) == 0 {
		return nil, err
	}
	return inst.describe(handles), nil
}

func (inst *instance) describe(handles []physicalDevice) []Device {
	devices := make([]Device, 0, len(handles))
	for _, h := range handles {
		p := inst.properties(h)
		name, _, _ := bytes.Cut(p.name[:], []byte{0})
		d := Device{
			Name:          string(name),
			APIVersion:    p.apiVersion,
			DriverVersion: p.driverVersion,
			VendorID:      p.vendorID,
			DeviceID:      p.deviceID,
			Type:          p.deviceType,
			ComputeQueue:  computeQueue(inst.queueFamilies(h)),
		}
		if d.ComputeGPU() {
			d.Cooperative = inst.cooperativeTile(h, d.APIVersion)
		}
		devices = append(devices, d)
	}
	return devices
}

func computeQueue(queues []queueFamilyProperties) int {
	for i, q := range queues {
		if q.count != 0 && q.flags&2 != 0 { // VK_QUEUE_COMPUTE_BIT
			return i
		}
	}
	return -1
}
