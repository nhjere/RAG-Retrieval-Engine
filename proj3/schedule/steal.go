package schedule

import (
	"math/rand"
	"proj3-redesigned/concurrent"
	"proj3-redesigned/dataset"
	"proj3-redesigned/index"
	"proj3-redesigned/search"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// define a task to break up clusters into parts
type task struct {
	cluster  int
	rowStart int
	rowEnd   int
}

// max rows per task
const chunkSize = 256

// runs IVF search with work stealing
func WorkSteal(idx *index.IVF, queries *dataset.Vectors, k, nprobe, threads int) [][]search.Result {
	results, _, _ := WorkStealTimed(idx, queries, k, nprobe, threads)
	return results
}

// Advanced Parallel Implementation - Work Stealing with Map Reduce
func WorkStealTimed(idx *index.IVF, queries *dataset.Vectors, k, nprobe, threads int) ([][]search.Result, []time.Duration, []int) {
	nlist := idx.Centroids.N

	// each query's list of clusters to search
	probes := make([][]int, queries.N)

	// shared results allocated for thread which will be populate concurrently
	partial := make([][]*search.TopK, threads)
	for t := range partial {
		partial[t] = make([]*search.TopK, queries.N)
	}

	// one query list per cluster (shared)
	byCluster := make([][]int, nlist)

	var tasks []task                              // empty list of tasks
	var remaining atomic.Int64                    // atomic counter of unfinished tasks
	results := make([][]search.Result, queries.N) // final results after scores merge
	deques := make([]*concurrent.Deque, threads)  // make a deque per thread
	mapTime := make([]time.Duration, threads)     // per thread time spent in the work loop
	steals := make([]int, threads)                // per thread count of successful steals

	// define barriers (2) - one after assignments, one after scanning
	bar := concurrent.NewBarrier(threads)

	var wg sync.WaitGroup
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func(t int) {

			defer wg.Done()
			qStart, qEnd := split(queries.N, threads, t)

			// probe each query's closest clusters
			for q := qStart; q < qEnd; q++ {
				probes[q] = idx.Probe(queries.Row(q), nprobe)
			}

			/* BARRIER 1: every thread waits until all threads have probed their queries */
			bar.Wait()

			// build tasks: thread 0 only, everyone else waits at the barrier
			if t == 0 {

				// define which queries probed each cluster
				for q, list := range probes {
					for _, c := range list {
						byCluster[c] = append(byCluster[c], q)
					}
				}

				// split every probed cluster into chunks of at most chunkSize rows
				for c := 0; c < nlist; c++ {
					if len(byCluster[c]) == 0 {
						continue
					}
					size := idx.Offsets[c+1] - idx.Offsets[c]
					for start := 0; start < size; start += chunkSize {
						end := start + chunkSize
						if end > size {
							end = size
						}
						tasks = append(tasks, task{cluster: c, rowStart: start, rowEnd: end})
					}
				}

				// one deque per thread, each big enough to hold every task
				for u := range deques {
					deques[u] = concurrent.NewDeque(len(tasks))
				}

				// deal task ids in a round robin style so each thread starts with a fair share
				for i := range tasks {
					deques[i%threads].PushBottom(i)
				}
				remaining.Store(int64(len(tasks)))
			}

			/* BARRIER 2: tasks, deques and byCluster are ready for everyone */

			bar.Wait()

			var busy time.Duration

			// define randome generator for thread
			rng := rand.New(rand.NewSource(int64(t) + 1))

			// continue until all remaining tasks are complete
			for remaining.Load() > 0 {

				// my newest task first
				id, ok := deques[t].PopBottom()

				// out of my own work so steal the oldest task from another random thread
				if !ok && threads > 1 {
					victim := (t + 1 + rng.Intn(threads-1)) % threads
					id, ok = deques[victim].Steal()
					if ok {
						steals[t]++
					}
				}

				// found nothing and others are finishing their last tasks
				if !ok {
					runtime.Gosched()
					continue
				}

				// start task timer
				taskStart := time.Now()

				// define chosen task's slice of the cluster
				tk := tasks[id]
				vecs, ids := idx.Cluster(tk.cluster)
				chunkVecs := vecs[tk.rowStart*idx.Dim : tk.rowEnd*idx.Dim]
				chunkIDs := ids[tk.rowStart:tk.rowEnd]

				// scan it for every query that probed this cluster
				for _, q := range byCluster[tk.cluster] {
					if partial[t][q] == nil {
						partial[t][q] = search.NewTopK(k)
					}
					search.ScanBlock(queries.Row(q), chunkVecs, chunkIDs, idx.Dim, partial[t][q])
				}

				busy += time.Since(taskStart)

				// one fewer task left for everyone
				remaining.Add(-1)
			}

			mapTime[t] = busy

			/* BARRIER 3: every task has been scanned */

			bar.Wait()

			// reduce: merge every thread's results for my queries
			for q := qStart; q < qEnd; q++ {
				top := search.NewTopK(k)
				for u := 0; u < threads; u++ {
					if p := partial[u][q]; p != nil {
						for _, r := range p.Results() {
							top.Push(r.ID, r.Score)
						}
					}
				}
				results[q] = top.Results()
			}

		}(t)
	}

	// wait until every thread has finished its reduce share
	wg.Wait()

	return results, mapTime, steals

}
