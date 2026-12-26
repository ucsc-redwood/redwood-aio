# Redwood All-in-One

> **This is an early version of [BetterTogether](https://github.com/ucsc-redwood/better-together), last updated in March 2025.**
> For the code of the IISWC 2025 paper, and for current development, use that repository.

Benchmarks and pipelined applications (CIFAR-10 inference and octree construction) for the CPU cores and
integrated GPU of heterogeneous SoCs, with OpenMP, CUDA and Vulkan kernels.

To cite this work, see [Citation](https://github.com/ucsc-redwood/better-together#citation) in BetterTogether.
The earlier Redwood framework (ISPASS 2023) is in [redwood-rt](https://github.com/xuyanwen2012/redwood-rt).

## Developer Notes

### Collecting benchmarks

Baseline

```bash
xmake r bm-cifar-dense-omp --benchmark_repetitions=5 --benchmark_filter=Baseline --benchmark_format=json > ./data/raw_benchmarks/cifar-dense-baseline.json
```
