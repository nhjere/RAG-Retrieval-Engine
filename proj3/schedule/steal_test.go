package schedule

import (
	"strconv"
	"testing"

	"proj3-redesigned/search"
)

func TestWorkStealMatchesSequential(t *testing.T) {
	_, idx, queries := testSetup()
	want := Sequential(idx, queries, 10, 5)

	for _, threads := range []int{1, 2, 3, 4, 7, 8, 12} {
		got := WorkSteal(idx, queries, 10, 5, threads)
		sameAll(t, "threads="+strconv.Itoa(threads), got, want)
	}
}

func TestWorkStealMatchesMapReduce(t *testing.T) {
	_, idx, queries := testSetup()

	for _, threads := range []int{2, 4, 8} {
		want := MapReduce(idx, queries, 10, 5, threads)
		got := WorkSteal(idx, queries, 10, 5, threads)
		sameAll(t, "threads="+strconv.Itoa(threads), got, want)
	}
}

func TestWorkStealAllClustersMatchesBruteForce(t *testing.T) {
	passages, idx, queries := testSetup()
	want := search.BruteForce(passages, queries, 10)
	got := WorkSteal(idx, queries, 10, testNlist, 4)
	sameAll(t, "nprobe=nlist", got, want)
}

func TestWorkStealMoreThreadsThanClusters(t *testing.T) {
	// many threads start with empty deques and must steal or wait without deadlock
	_, idx, queries := testSetup()
	want := Sequential(idx, queries, 10, 5)
	got := WorkSteal(idx, queries, 10, 5, testNlist+10)
	sameAll(t, "threads > nlist", got, want)
}

func TestWorkStealTimedReportsEveryThread(t *testing.T) {
	_, idx, queries := testSetup()
	const threads = 4

	results, mapTime, steals := WorkStealTimed(idx, queries, 10, 5, threads)

	if len(results) != queries.N {
		t.Fatalf("got %d result lists, want %d", len(results), queries.N)
	}
	if len(mapTime) != threads || len(steals) != threads {
		t.Fatalf("got %d times and %d steal counts, want %d of each", len(mapTime), len(steals), threads)
	}
	for th, s := range steals {
		if s < 0 {
			t.Errorf("thread %d has negative steal count %d", th, s)
		}
	}
}
