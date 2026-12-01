package concurrent

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestDequeOwnerIsLastInFirstOut(t *testing.T) {
	q := NewDeque(8)
	for i := 1; i <= 5; i++ {
		q.PushBottom(i)
	}
	for want := 5; want >= 1; want-- {
		got, ok := q.PopBottom()
		if !ok || got != want {
			t.Fatalf("PopBottom = %d, %v; want %d, true", got, ok, want)
		}
	}
	if _, ok := q.PopBottom(); ok {
		t.Fatal("PopBottom on an empty deque should return false")
	}
}

func TestDequeThiefIsFirstInFirstOut(t *testing.T) {
	q := NewDeque(8)
	for i := 1; i <= 5; i++ {
		q.PushBottom(i)
	}
	for want := 1; want <= 5; want++ {
		got, ok := q.Steal()
		if !ok || got != want {
			t.Fatalf("Steal = %d, %v; want %d, true", got, ok, want)
		}
	}
	if _, ok := q.Steal(); ok {
		t.Fatal("Steal on an empty deque should return false")
	}
}

func TestDequeEmptyAfterMixedUse(t *testing.T) {
	// pop and steal from both ends until empty, then reuse the deque
	q := NewDeque(16)
	for i := 0; i < 4; i++ {
		q.PushBottom(i)
	}
	q.Steal()
	q.PopBottom()
	q.Steal()
	q.PopBottom()
	if _, ok := q.PopBottom(); ok {
		t.Fatal("deque should be empty")
	}
	if _, ok := q.Steal(); ok {
		t.Fatal("deque should be empty")
	}
	q.PushBottom(42)
	if got, ok := q.PopBottom(); !ok || got != 42 {
		t.Fatalf("after reuse PopBottom = %d, %v; want 42, true", got, ok)
	}
}

// runStress has one owner and several thieves take every task at once,
// and checks that each task comes out exactly once
func runStress(t *testing.T, n, thieves int, pushWhileStealing bool) {
	t.Helper()
	q := NewDeque(n)
	taken := make([]atomic.Int32, n)
	var done atomic.Bool

	if !pushWhileStealing {
		for i := 0; i < n; i++ {
			q.PushBottom(i)
		}
	}

	var wg sync.WaitGroup
	for th := 0; th < thieves; th++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !done.Load() {
				if task, ok := q.Steal(); ok {
					taken[task].Add(1)
				}
			}
		}()
	}

	// owner: optionally push while thieves steal, popping now and then
	if pushWhileStealing {
		for i := 0; i < n; i++ {
			q.PushBottom(i)
			if i%3 == 0 {
				if task, ok := q.PopBottom(); ok {
					taken[task].Add(1)
				}
			}
		}
	}
	for {
		task, ok := q.PopBottom()
		if !ok {
			break
		}
		taken[task].Add(1)
	}

	// let the thieves finish any steal in progress, then stop them
	deadline := time.Now().Add(5 * time.Second)
	for {
		total := 0
		for i := range taken {
			total += int(taken[i].Load())
		}
		if total >= n || time.Now().After(deadline) {
			break
		}
		time.Sleep(time.Millisecond)
	}
	done.Store(true)
	wg.Wait()

	for i := range taken {
		if c := taken[i].Load(); c != 1 {
			t.Fatalf("task %d was taken %d times, want exactly 1", i, c)
		}
	}
}

func TestDequeStressPrefilled(t *testing.T) {
	// how steal.go uses it: fill first, then owner pops while thieves steal
	for round := 0; round < 20; round++ {
		runStress(t, 5000, 4, false)
	}
}

func TestDequeStressPushWhileStealing(t *testing.T) {
	for round := 0; round < 20; round++ {
		runStress(t, 5000, 4, true)
	}
}
