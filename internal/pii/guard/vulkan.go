package guard

import (
	"fmt"
	"log"
	"math"

	"github.com/yetone/magpie/internal/pii/guard/vulkan"
)

const vulkanMin = 16

func (m *Model) vulkanActive() bool {
	return m.vk != nil && !m.vkClosed.Load() && m.vkFail.Load() == nil
}

// VulkanError is logged for diagnostics, not shown as a model failure.
type VulkanError string

func (e VulkanError) Error() string { return string(e) }

func (m *Model) failVulkan(err error) {
	reason := VulkanError(err.Error())
	if m.vkFail.CompareAndSwap(nil, &reason) {
		log.Printf("pii: Vulkan unavailable, using CPU: %v", err)
	}
	if m.vk != nil {
		m.vk.Close()
	}
}

func openVulkan(dir string, nt *net, check func(*vulkan.Model) error) (*vulkan.Model, error) {
	matrix := func(q *qmat, bias []float32) vulkan.Matrix {
		return vulkan.Matrix{Values: q.w, Scale: q.scale, Zero: q.zp, Bias: bias}
	}
	w := vulkan.Weights{
		Embedding: vulkan.Embedding{
			Word: nt.word, WordScale: nt.wordScale, WordZero: nt.wordZP,
			Pos: nt.pos, PosIDs: nt.posIDs, Type: nt.typ,
			Gamma: nt.embLNw, Beta: nt.embLNb,
		},
		Classifier: matrix(&nt.cls, nt.clsBias),
	}
	for i := range nt.layers {
		l := &nt.layers[i]
		w.Layers[i] = vulkan.Layer{
			QKV: matrix(&l.qkv, l.qkvBias), Attention: matrix(&l.attnOut, l.attnBias),
			Up: matrix(&l.up, l.upBias), Down: matrix(&l.down, l.downBias),
			Gamma1: l.ln1w, Beta1: l.ln1b, Gamma2: l.ln2w, Beta2: l.ln2b, Smooth: l.smooth,
		}
	}
	return vulkan.Open(dir, &w, check)
}

// As with npuRead, tests can exercise a driver error without losing a device.
var vulkanRead = (*Model).vulkanLogits

func (m *Model) vulkanLogits(ids []int) ([]float32, error) {
	return m.vk.RunIDs(ids)
}

// Reject incomplete and non-finite scores before indexing them, even if
// the top label on the probe would have matched by accident.
func (m *Model) readVulkan(ids []int) ([]float32, error) {
	scores, err := vulkanRead(m, ids)
	if err != nil {
		return nil, err
	}
	if want := len(ids) * m.net.labels; len(scores) != want {
		return nil, fmt.Errorf("Vulkan gave %d scores, want %d", len(scores), want)
	}
	for _, v := range scores {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("Vulkan returned non-finite logits")
		}
	}
	return scores, nil
}

// A small rounding difference before dynamic quantization can flip a BIO
// tag or move a span across Floor. Recheck uncertain windows on the CPU;
// the two special tokens never take part in decoding.
func vulkanUncertain(scores []float32) bool {
	k := len(labels)
	for i := k; i < len(scores)-k; i += k {
		row := scores[i : i+k]
		a, b := topTwo(row)
		var sum float64
		for _, x := range row {
			sum += math.Exp(float64(x - row[a]))
		}
		p := 1 / sum
		if p*(1-math.Exp(float64(row[b]-row[a]))) < npuMargin || (a != 0 && math.Abs(p-Floor) < npuMargin/2) {
			return true
		}
	}
	return false
}

// TryVulkan is called once after Load, before sharing the model. Keep the
// existing accelerator and its diagnostics when CoreML or an NPU is present.
func (m *Model) TryVulkan(dir string) {
	if m.ml == nil && m.npu == nil && !m.hasNPU && m.NPUErr == nil {
		m.loadVulkan(dir)
	}
}

// Never send a real window to a driver until its probe agrees with bert.go.
func (m *Model) loadVulkan(dir string) {
	var ids []int
	var want []float32
	vk, err := openVulkan(dir, m.net, func(candidate *vulkan.Model) error {
		if ids == nil {
			ids = tokenIDs(m.tok.encode(npuProbe), 0)
			want = m.net.logits(ids, 1)
		}
		probe := Model{net: m.net, vk: candidate}
		got, err := probe.readVulkan(ids)
		if err != nil {
			return err
		}
		return labelsAgree(got, want, m.net.labels)
	})
	if err != nil {
		m.failVulkan(err)
		return
	}
	m.vk = vk
}
