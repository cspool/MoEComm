# Physical RTX 4090 calibration

`run_4090_calibration.sh` uses only the CUDA Driver ABI exposed by
`libcuda.so`; the embedded PTX is JIT-compiled by the installed NVIDIA driver,
so a CUDA toolkit or PyTorch is not required. It measures one GPU at a time:

- a 256 MiB device-to-device streaming copy (read + write bandwidth);
- empty persistent-task launch latency.

The output is marked `SINGLE_GPU_CALIBRATION_ONLY`. It is used as a local
sanity check for memory/launch scales and is never described as a real
NVLink/NVSwitch or multi-GPU DySHARP reproduction. The GH200/NVL32 results are
always marked `SIMULATED_MULTI_GPU`.

Run:

```bash
bash calibration/run_4090_calibration.sh
```
