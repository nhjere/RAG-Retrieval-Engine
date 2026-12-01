package concurrent

import (
	// "proj3-redesigned/dataset"
	"sync/atomic"
)

type Task struct {
}

type Deque struct {
	buffer   []int
	capacity int64
	top      atomic.Int64 // next slot thieves steal from
	bottom   atomic.Int64 // next free slot at at owner's end
}

// Create a double-ended queue with fixed capacity
func NewDeque(capacity int) *Deque {
	return &Deque{
		buffer:   make([]int, capacity),
		capacity: int64(capacity),
	}
}

// owner only (removes tasks from deque)
func (q *Deque) PopBottom() (int, bool) {
	b := q.bottom.Load() - 1
	// claim slot b
	q.bottom.Store(b)
	// check thief location
	t := q.top.Load()
	// deque was empty: undo the claim
	if t > b {
		q.bottom.Store(b + 1)
		return 0, false
	}
	// define task from bottom position
	task := q.buffer[b%q.capacity]
	// 1 or more tasks remain and the thief cannot reach them so pop
	if t < b {
		return task, true
	}
	// t == b so a last task remains which a thief may steal
	wins := q.top.CompareAndSwap(t, t+1)
	q.bottom.Store(t + 1)
	if wins {
		return task, true
	}
	return 0, false
}

// owner only (pushes tasks to bottom of deque)
func (q *Deque) PushBottom(task int) bool {
	b := q.bottom.Load()
	// check capacity
	if b-q.top.Load() >= q.capacity {
		panic("deque full")
	}
	// write task into its slot
	q.buffer[b%int64(q.capacity)] = task
	// makes task visible  to thieves
	q.bottom.Store(b + 1)
	return true
}

// any thread except the owner can steal
func (q *Deque) Steal() (int, bool) {
	t := q.top.Load()
	b := q.bottom.Load()
	// deque is empty
	if t >= b {
		return 0, false
	}
	// read oldest task
	task := q.buffer[t%q.capacity]

	// try claiming it
	if q.top.CompareAndSwap(t, t+1) {
		return task, true
	}
	return 0, false
}
