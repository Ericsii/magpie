package guard

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/pii/guard/vulkan"
)

// Use the checked-in tokenizer corpus. Only the pinned model itself comes
// from MAGPIE_GUARD_DIR; the tests never fetch or log input text.
func vulkanCorpus(t *testing.T) []string {
	t.Helper()
	data, err := os.ReadFile("testdata/tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct{ Text string }
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	texts := make([]string, len(cases))
	for j, c := range cases {
		texts[j] = c.Text
	}
	return texts
}

func vulkanModel(t *testing.T) *Model {
	t.Helper()
	path := dir(t)
	devices, err := vulkan.Probe()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(devices, vulkan.Device.ComputeGPU) {
		t.Skip("no Vulkan compute GPU")
	}
	modelDir := guardCopyDir(t, path)
	m, err := Load(modelDir)
	if err != nil {
		t.Fatal(err)
	}
	m.TryVulkan(modelDir)
	t.Cleanup(m.Close)
	if m.ml != nil || m.hasNPU {
		// Exercise Vulkan even on machines where another backend wins.
		m.Close()
		m = &Model{tok: m.tok, net: m.net}
		m.loadVulkan(modelDir)
		t.Cleanup(m.Close)
	}
	assertVulkan(t, m)
	t.Logf("active cooperative matrix tile (zero = generic): %+v", m.vk.Cooperative)
	return m
}

func assertVulkan(t *testing.T, m *Model) {
	t.Helper()
	if via, device, err := m.Backend(); via != "Vulkan" || device == "" || err != nil || !m.vulkanActive() {
		t.Fatalf("expected an active Vulkan device, got %q %q: %v", via, device, err)
	}
}

func windowIDs(m *Model, text string) []int { return tokenIDs(m.tok.encode(text), 0) }

func TestVulkanMatchesGo(t *testing.T) {
	m := vulkanModel(t)
	checkVulkanCorpus(t, m)
}

// A generic retry must not count as a successful cooperative inference.
func TestVulkanCooperativeMatchesGo(t *testing.T) {
	m := vulkanModel(t)
	if m.vk.Cooperative.M == 0 {
		devices, err := vulkan.Probe()
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range devices {
			if d.Name == m.vk.Device && d.DriverVersion == m.vk.DriverVersion && d.Cooperative.M != 0 {
				t.Fatal("eligible GPU fell back to generic compute during initialization or accuracy check")
			}
		}
		t.Skip("selected GPU has no compatible cooperative matrix tile")
	}
	checkVulkanCorpus(t, m)
}

func checkVulkanCorpus(t *testing.T, m *Model) {
	t.Helper()
	cpu := &Model{tok: m.tok, net: m.net}
	texts := vulkanCorpus(t)
	// A joined document exercises overlapping windows and a partial tail.
	joined := strings.Join(texts, "\n")
	if len(m.tok.encode(joined)) < maxPos {
		t.Fatal("test corpus does not fill a window")
	}
	var tokens, same, scores, spans, windows, rechecked int
	var rawHits, rawCount, referenceCount int
	var sq, norm, peak, spanGap float64
	for j, text := range append(texts, joined) {
		toks := m.tok.encode(text)
		starts := windowStarts(len(toks))
		cpuScores, gpuScores := make([][]float32, len(starts)), make([][]float32, len(starts))
		for w, start := range starts {
			ids := tokenIDs(toks, start)
			windows++
			want := cpu.net.logits(ids, Cores())
			got, err := m.readVulkan(ids) // no CPU fallback allowed in the comparison
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(want) {
				t.Fatalf("case %d: got %d scores, want %d", j, len(got), len(want))
			}
			for k, v := range got {
				diff := float64(v) - float64(want[k])
				sq += diff * diff
				norm += float64(want[k]) * float64(want[k])
				peak = max(peak, math.Abs(diff))
			}
			scores += len(got)
			if vulkanUncertain(got) {
				rechecked++
			}
			for k := 0; k < len(got); k += len(labels) {
				tokens++
				if argmax(got[k:k+len(labels)]) == argmax(want[k:k+len(labels)]) {
					same++
				}
			}
			cpuScores[w], gpuScores[w] = want, got
		}
		want, raw := decodeWindows(toks, starts, cpuScores), decodeWindows(toks, starts, gpuScores)
		rawCount += len(raw)
		referenceCount += len(want)
		for _, a := range want {
			for _, b := range raw {
				if a.Start == b.Start && a.End == b.End && a.Label == b.Label {
					rawHits++
					break
				}
			}
		}
		got := m.Find(text)
		if !m.vulkanActive() {
			t.Fatalf("case %d: Vulkan disabled: %v", j, m.vkFail.Load())
		}
		if len(got) != len(want) {
			t.Errorf("case %d: Vulkan found %d spans, CPU %d", j, len(got), len(want))
			continue
		}
		for k, a := range want {
			b := got[k]
			gap := math.Abs(a.Score - b.Score)
			if a.Start != b.Start || a.End != b.End || a.Label != b.Label || !(gap <= .25) {
				t.Errorf("case %d span %d: GPU %+v, CPU %+v", j, k, b, a)
			}
			spanGap = max(spanGap, gap)
			spans++
		}
	}
	relative := math.Sqrt(sq / norm)
	t.Logf("%d fixtures + joined text: %d logits, RMSE %.6g, relative L2 %.6g, peak %.6g; labels %d/%d; spans %d, max score gap %.6g", len(texts), scores, math.Sqrt(sq/float64(scores)), relative, peak, same, tokens, spans, spanGap)
	t.Logf("raw spans: %d matching, %d GPU, %d CPU; %d/%d windows near decision boundaries", rawHits, rawCount, referenceCount, rechecked, windows)
	if !(relative < .1) || tokens == 0 || same*100 < tokens*99 || spans == 0 || rechecked == windows || rawHits == 0 {
		t.Fatal("Vulkan and CPU predictions diverged")
	}
}

func TestVulkanWindow(t *testing.T) {
	m := vulkanModel(t)
	ids := windowIDs(m, strings.Join(vulkanCorpus(t), "\n"))
	if len(ids) != maxPos {
		t.Fatalf("got %d tokens, want %d", len(ids), maxPos)
	}
	// Warm both paths. Report only real GPU executions, not CPU fallback.
	if _, err := m.readVulkan(ids); err != nil {
		t.Fatal(err)
	}
	m.net.logits(ids, Cores())
	var cpu, gpu [5]time.Duration
	for j := range cpu {
		start := time.Now()
		want := m.net.logits(ids, Cores())
		cpu[j] = time.Since(start)
		start = time.Now()
		got, err := m.readVulkan(ids)
		gpu[j] = time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		if err := labelsAgree(got, want, len(labels)); err != nil {
			t.Fatal(err)
		}
	}
	slices.Sort(cpu[:])
	slices.Sort(gpu[:])
	t.Logf("%s/%s, GPU %q, driver %#x; %d tokens including embeddings and readback, median of %d: CPU (%d cores) %v, Vulkan %v", runtime.GOOS, runtime.GOARCH, m.vk.Device, m.vk.DriverVersion, len(ids), len(cpu), Cores(), cpu[2], gpu[2])
}

func TestVulkanWindowSelection(t *testing.T) {
	// A tie in a special token is immaterial. A tie in a real token must
	// trigger CPU review, even when the best label is O.
	k := len(labels)
	scores := make([]float32, 3*k)
	scores[k] = 10
	if vulkanUncertain(scores) {
		t.Fatal("special tokens forced CPU review")
	}
	scores[k+1] = 10
	if !vulkanUncertain(scores) {
		t.Fatal("an ambiguous BIO label was trusted")
	}
	clear(scores)
	scores[k+1] = float32(math.Log(float64(k - 1)))
	if !vulkanUncertain(scores) {
		t.Fatal("a span at the score floor was trusted")
	}
}

func vulkanCPUReference(t *testing.T, path string) *Model {
	t.Helper()
	m, err := Load(guardCopyDir(t, path))
	if err != nil {
		t.Fatal(err)
	}
	m.Close()
	return &Model{tok: m.tok, net: m.net}
}

func TestVulkanFailureFallsBack(t *testing.T) {
	m := vulkanCPUReference(t, dir(t))
	m.vk = &vulkan.Model{}
	defer m.Close()
	saved := vulkanRead
	t.Cleanup(func() { vulkanRead = saved })
	calls := 0
	vulkanRead = func(*Model, []int) ([]float32, error) {
		calls++
		return nil, errors.New("VK_ERROR_DEVICE_LOST")
	}
	toks := m.tok.encode(strings.Join(vulkanCorpus(t), "\n"))
	for _, n := range []int{vulkanMin - 1, vulkanMin, vulkanMin + 1} {
		ids := tokenIDs(toks[:n-2], 0)
		if !slices.Equal(m.logits(ids, 1), m.net.logits(ids, 1)) {
			t.Fatalf("%d tokens: CPU did not recover window", n)
		}
		if (n < vulkanMin && calls != 0) || (n >= vulkanMin && calls != 1) {
			t.Fatalf("%d tokens: %d driver calls", n, calls)
		}
	}
	cpu := &Model{tok: m.tok, net: m.net}
	for _, text := range vulkanCorpus(t) {
		if spans := cpu.Find(text); len(spans) > 0 {
			if !slices.Equal(m.Find(text), spans) || calls != 1 {
				t.Fatal("device loss changed spans or retried the driver")
			}
			break
		}
	}
	if via, dev, err := m.Backend(); via != "" || dev != "CPU" || err == nil || err.Error() != "VK_ERROR_DEVICE_LOST" {
		t.Fatalf("after device loss: %q %q %v", via, dev, err)
	}
}

// A failed GPU read may return the right number of floats and still be
// unusable. Check these without a driver or model download in CI.
func TestVulkanInvalidRead(t *testing.T) {
	saved := vulkanRead
	t.Cleanup(func() { vulkanRead = saved })
	m := &Model{net: &net{labels: len(labels)}}
	ids := make([]int, vulkanMin)
	for _, tc := range []struct {
		name string
		v    float32
	}{
		{"short", 0}, {"NaN", float32(math.NaN())}, {"Inf", float32(math.Inf(1))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			vulkanRead = func(*Model, []int) ([]float32, error) {
				out := make([]float32, len(ids)*len(labels))
				if tc.name == "short" {
					return out[:len(out)-1], nil
				}
				out[len(out)-1] = tc.v
				return out, nil
			}
			if _, err := m.readVulkan(ids); err == nil {
				t.Fatal("accepted invalid logits")
			}
		})
	}
}

func TestVulkanMissingDriver(t *testing.T) {
	path := dir(t)
	if devices, err := vulkan.Probe(); err != nil {
		t.Fatal(err)
	} else if slices.ContainsFunc(devices, vulkan.Device.ComputeGPU) {
		t.Skip("compute GPU present")
	}
	m := vulkanCPUReference(t, path)
	m.TryVulkan(t.TempDir())
	defer m.Close()
	if m.vk != nil || m.vkFail.Load() != nil {
		t.Fatal("absent driver should leave the CPU model available without error")
	}
	text := strings.Join(vulkanCorpus(t), "\n")
	ids := tokenIDs(m.tok.encode(text)[:32], 0)
	if !slices.Equal(m.logits(ids, 1), m.net.logits(ids, 1)) {
		t.Fatal("no-driver result differs from CPU")
	}
}

func TestVulkanRejectsBadProbe(t *testing.T) {
	m := vulkanModel(t)
	defer m.Close()
	saved := vulkanRead
	t.Cleanup(func() { vulkanRead = saved })
	vulkanRead = func(m *Model, ids []int) ([]float32, error) {
		scores, err := saved(m, ids)
		if err != nil {
			return nil, err
		}
		for i := 0; i < len(scores); i += len(labels) {
			row := scores[i : i+len(labels)]
			row[(argmax(row)+1)%len(labels)] += 100
		}
		return scores, nil
	}
	bad := &Model{net: m.net, tok: m.tok}
	bad.loadVulkan(t.TempDir())
	defer bad.Close()
	if via, dev, err := bad.Backend(); bad.vk != nil || via != "" || dev != "CPU" || err == nil || !strings.Contains(err.Error(), "labels a check") {
		t.Fatalf("bad probe: %q %q %v", via, dev, err)
	}
}

func TestVulkanConcurrentClose(t *testing.T) {
	m := vulkanModel(t)
	ids := tokenIDs(m.tok.encode(strings.Join(vulkanCorpus(t), "\n"))[:62], 0)
	cpu := m.net.logits(ids, 1)
	gpu, err := m.vulkanLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	short := ids[:vulkanMin-1]
	if !slices.Equal(m.logits(short, 1), m.net.logits(short, 1)) {
		t.Fatal("short window did not use CPU")
	}
	if via, dev, err := m.Backend(); via != "" || dev != "CPU" || err != nil || !m.vulkanActive() {
		t.Fatalf("short window: %q %q %v", via, dev, err)
	}
	if !slices.Equal(m.logits(ids, 1), gpu) {
		t.Fatal("long window did not resume GPU reads")
	}
	assertVulkan(t, m)
	var wg sync.WaitGroup
	other := tokenIDs(m.tok.encode(npuProbe), 0)
	otherGPU, err := m.vulkanLogits(other)
	if err != nil {
		t.Fatal(err)
	}
	for worker := range 4 {
		wg.Go(func() {
			for round := range 4 {
				input, want := ids, gpu
				if (worker+round)%2 != 0 {
					input, want = other, otherGPU
				}
				got, err := m.vulkanLogits(input)
				if err != nil || !slices.Equal(got, want) {
					t.Errorf("concurrent Vulkan scores changed: %v", err)
					return
				}
			}
		})
	}
	wg.Wait()
	for range 4 {
		wg.Go(func() {
			got := m.logits(ids, 1)
			if !slices.Equal(got, gpu) && !slices.Equal(got, cpu) {
				t.Error("concurrent read returned different scores")
			}
		})
	}
	wg.Go(m.Close)
	wg.Wait()
	m.Close()
	if _, err := m.vulkanLogits(ids); !errors.Is(err, vulkan.ErrClosed) {
		t.Fatalf("read after close: %v", err)
	}
	if !slices.Equal(m.logits(ids, 1), cpu) {
		t.Fatal("read after close did not use CPU")
	}
	if via, dev, err := m.Backend(); via != "" || dev != "CPU" || err != nil {
		t.Fatalf("after close: %q %q %v", via, dev, err)
	}
}
