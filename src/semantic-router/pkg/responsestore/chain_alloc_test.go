package responsestore

import (
	"context"
	"fmt"
	"runtime"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

var chainBackends = []struct {
	name string
	open func(tb testing.TB) ResponseStore
}{
	{"memory", func(tb testing.TB) ResponseStore {
		store, err := NewMemoryStore(StoreConfig{Enabled: true})
		if err != nil {
			tb.Fatalf("NewMemoryStore: %v", err)
		}
		tb.Cleanup(func() { _ = store.Close() })
		return store
	}},
	{"redis", func(tb testing.TB) ResponseStore {
		return newMiniredisStore(tb)
	}},
}

// storeLinearChain stores r0..r(n-1), each pointing at the one before, and
// returns the newest ID.
func storeLinearChain(tb testing.TB, store ResponseStore, n int) string {
	tb.Helper()
	previous := ""
	for index := range n {
		id := fmt.Sprintf("r%d", index)
		if err := store.StoreResponse(context.Background(), &responseapi.StoredResponse{ID: id, PreviousResponseID: previous}); err != nil {
			tb.Fatalf("StoreResponse(%s): %v", id, err)
		}
		previous = id
	}
	return previous
}

func readOldestFirst(tb testing.TB, store ResponseStore, leaf string, n int) {
	tb.Helper()
	chain, err := store.GetConversationChain(context.Background(), leaf)
	if err != nil || len(chain) != n {
		tb.Fatalf("GetConversationChain(%s) = %d entries, err %v; want %d", leaf, len(chain), err, n)
	}
	for index, record := range chain {
		if want := fmt.Sprintf("r%d", index); record.ID != want {
			tb.Fatalf("chain[%d].ID = %q, want %q", index, record.ID, want)
		}
	}
}

// minBytesPerRead returns the fewest heap bytes any one of several reads
// allocated. The minimum discards allocations from unrelated goroutines.
func minBytesPerRead(t *testing.T, store ResponseStore, leaf string) uint64 {
	t.Helper()
	var best uint64
	var before, after runtime.MemStats
	for sample := range 7 {
		runtime.ReadMemStats(&before)
		_, err := store.GetConversationChain(context.Background(), leaf)
		runtime.ReadMemStats(&after)
		if err != nil {
			t.Fatalf("GetConversationChain(%s): %v", leaf, err)
		}
		if used := after.TotalAlloc - before.TotalAlloc; sample == 0 || used < best {
			best = used
		}
	}
	return best
}

// Reading a chain ten times longer should cost about ten times the bytes.
// Prepending each link copies everything collected so far, which made a
// 1,000-link read cost about 30 to 60 times a 100-link read.
func TestGetConversationChainAllocationGrowsLinearly(t *testing.T) {
	const short, long, maxRatio = 100, 1000, 15
	for _, backend := range chainBackends {
		t.Run(backend.name, func(t *testing.T) {
			shortStore, longStore := backend.open(t), backend.open(t)
			shortLeaf := storeLinearChain(t, shortStore, short)
			longLeaf := storeLinearChain(t, longStore, long)
			readOldestFirst(t, shortStore, shortLeaf, short)
			readOldestFirst(t, longStore, longLeaf, long)

			shortBytes := minBytesPerRead(t, shortStore, shortLeaf)
			longBytes := minBytesPerRead(t, longStore, longLeaf)
			if shortBytes == 0 {
				t.Fatalf("a %d-link read allocated 0 bytes", short)
			}
			ratio := float64(longBytes) / float64(shortBytes)
			t.Logf("%d links: %d B, %d links: %d B, ratio %.1f", short, shortBytes, long, longBytes, ratio)
			if ratio > maxRatio {
				t.Errorf("a %d-link read allocated %.1fx the bytes of a %d-link read, want at most %dx", long, ratio, short, maxRatio)
			}
		})
	}
}

func TestGetConversationChainShortChainsKeepOrder(t *testing.T) {
	for _, backend := range chainBackends {
		for _, n := range []int{1, 2, 3} {
			t.Run(fmt.Sprintf("%s/%d", backend.name, n), func(t *testing.T) {
				store := backend.open(t)
				readOldestFirst(t, store, storeLinearChain(t, store, n), n)
			})
		}
	}
}

func BenchmarkGetConversationChain(b *testing.B) {
	for _, backend := range chainBackends {
		for _, n := range []int{1, 10, 100, 1000} {
			b.Run(fmt.Sprintf("%s/%d", backend.name, n), func(b *testing.B) {
				store := backend.open(b)
				leaf := storeLinearChain(b, store, n)
				readOldestFirst(b, store, leaf, n)
				b.ReportAllocs()
				for b.Loop() {
					if _, err := store.GetConversationChain(context.Background(), leaf); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
