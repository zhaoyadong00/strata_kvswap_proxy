# Hardware Configuration

The benchmarks and test data in this repository were collected on the reference machine below.
Your results will vary with different hardware.

## Reference test machine

| Component | Model | Notes |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB | GDDR7, ~448 GB/s, PCIe Gen5 x8, 180 W VBIOS power cap |
| CPU | Intel Core i5-14600KF | 6 P-cores + 8 E-cores / 20 threads, no AVX-512 |
| Memory | 32 GB DDR5-6000 (single channel) | Theoretical peak ~48 GB/s — see note below |
| SSD | ZhiTai TiPlus7100 2 TB | PCIe Gen4 x4, DRAM-less (HMB) |
| Motherboard | MSI MAG B760M MORTAR II (MS-7E13) | |
| OS | RHEL 9.8 | Kernel 5.14.0-687 |

### Memory configuration note

The reference machine runs a **single** DDR5 module. Single-channel DDR5-6000 peaks at ~48 GB/s,
which is a hard bottleneck for the L2 (host RAM) tier when streaming expert weights. Adding a
second module to run dual channel (~96 GB/s) is the single largest hardware upgrade for this
workload.

### GPU VRAM budget

With the reference model (a 35B-class MoE model, UD-IQ4_XS quantization, 224K context, q8_0 KV),
the backend uses ~14.9 GiB of the 16 GiB VRAM, leaving ~1.4 GiB of headroom. This is the practical
ceiling — see [Benchmarks](benchmarks.md) for the measured context limits.