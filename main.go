package main

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

const (
	// How long to measure each run
	benchDuration = 2 * time.Second
	// How long to warmup before measuring
	warmupDuration = 500 * time.Millisecond
	// Workers process work in large chunks to avoid sync overhead in the hot path
	chunkSize = 1_000_000
)

// cpuIntensiveWork does a tight loop of integer arithmetic.
// It returns a value derived from the computation so the compiler
// cannot optimize away the loop.
func cpuIntensiveWork(iterations int) int64 {
	var x uint64 = 1
	for i := 0; i < iterations; i++ {
		// LCG + xorshift mix — pure ALU, no memory, no function calls
		x = x*6364136223846793005 + 1
		x ^= x >> 17
		x ^= x << 31
		x ^= x >> 8
	}
	// Use the result so the loop isn't dead-code eliminated
	return int64(x)
}

// runBenchmark spins up 'workers' goroutines, lets them warm up,
// then measures throughput for 'duration'.
func runBenchmark(workers int, duration time.Duration) float64 {
	var stop atomic.Bool
	var totalOps atomic.Int64

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var localOps int64
			var localAcc int64
			for !stop.Load() {
				// Process a large chunk before checking the stop flag again.
				// This keeps the hot loop 100% CPU-bound with zero channel/select overhead.
				localAcc += cpuIntensiveWork(chunkSize)
				localOps += int64(chunkSize)
			}
			// Prevent the compiler from optimizing away localAcc
			if localAcc < 0 {
				totalOps.Add(localOps)
			} else {
				totalOps.Add(localOps)
			}
		}()
	}

	// Warmup
	time.Sleep(warmupDuration)

	// Measure
	start := time.Now()
	time.Sleep(duration)
	elapsed := time.Since(start)

	// Signal stop and wait
	stop.Store(true)
	wg.Wait()

	return float64(totalOps.Load()) / elapsed.Seconds()
}

// scalingCurve runs benchmarks for 1, 2, 4, ... up to maxWorkers
// and prints a nice table.
func scalingCurve(maxWorkers int) {
	fmt.Printf("\nScaling Curve (%s per point):\n", benchDuration)
	fmt.Println("Workers | Ops/sec      | Scaling | Efficiency")
	fmt.Println("--------|--------------|---------|------------")

	var baseline float64
	for _, workers := range workerSteps(maxWorkers) {
		opss := runBenchmark(workers, benchDuration)
		if workers == 1 {
			baseline = opss
		}
		scaling := opss / baseline
		efficiency := (scaling / float64(workers)) * 100.0
		fmt.Printf(" %5d  | %12.2f | %7.2fx | %10.1f%%\n", workers, opss, scaling, efficiency)
	}
}

// workerSteps returns a slice of worker counts to test.
func workerSteps(max int) []int {
	steps := []int{1}
	for w := 2; w <= max; w *= 2 {
		steps = append(steps, w)
	}
	if steps[len(steps)-1] != max {
		steps = append(steps, max)
	}
	return steps
}

func main() {
	numCPU := runtime.NumCPU()
	fmt.Println("========================================")
	fmt.Println("     Go Multi-Core CPU Benchmark")
	fmt.Println("========================================")
	fmt.Printf("Logical CPUs:  %d\n", numCPU)
	fmt.Printf("GOMAXPROCS:    %d\n", runtime.GOMAXPROCS(0))
	fmt.Println()

	// --- Single-Core Baseline ---
	fmt.Println("Running single-core benchmark...")
	singleOps := runBenchmark(1, benchDuration)
	fmt.Printf("Single-Core: %.2f ops/sec\n\n", singleOps)

	// --- All-Core Benchmark ---
	fmt.Printf("Running multi-core benchmark (%d workers)...\n", numCPU)
	multiOps := runBenchmark(numCPU, benchDuration)
	fmt.Printf("Multi-Core:  %.2f ops/sec\n", multiOps)

	// --- Summary ---
	idealOps := singleOps * float64(numCPU)
	efficiency := (multiOps / idealOps) * 100.0
	fmt.Println()
	fmt.Println("========================================")
	fmt.Println("           Summary")
	fmt.Println("========================================")
	fmt.Printf("Single-Core:  %.2f ops/sec\n", singleOps)
	fmt.Printf("Multi-Core:   %.2f ops/sec\n", multiOps)
	fmt.Printf("Ideal:        %.2f ops/sec\n", idealOps)
	fmt.Printf("Scaling:      %.2fx\n", multiOps/singleOps)
	fmt.Printf("Efficiency:   %.1f%%\n", efficiency)
	fmt.Println("========================================")

	// --- Scaling Curve ---
	scalingCurve(numCPU)
	fmt.Println()
	fmt.Println("Note: Efficiency < 100%% can be due to:")
	fmt.Println("  - SMT/Hyper-Threading (2 logical cores share 1 physical core)")
	fmt.Println("  - Thermal throttling under sustained all-core load")
	fmt.Println("  - Memory bandwidth limits (this test is pure ALU, but still uses some cache)")
	fmt.Println("  - OS scheduling / background processes")
}
