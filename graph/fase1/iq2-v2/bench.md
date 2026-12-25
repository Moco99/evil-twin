>> m-iq2-v2-bench: systemd-run --user --pipe --wait --collect -p MemoryHigh=22G -p MemoryMax=25G --working-directory=/home/moco/qwen4/eval /home/moco/qwen4/llama.cpp/build/bin/llama-bench -m /home/moco/qwen4/gguf/qwen4-IQ2_XXS-v2.gguf -fitt 1024 -p 512 -n 128 -r 3 -o md
Running as unit: run-u13.service; invocation ID: 6a9102d8b99d49f196aa544c33c28562
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 16283 MiB):
  Device 0: NVIDIA GeForce RTX 5060 Ti, compute capability 12.0, VMM: yes, VRAM: 16283 MiB
| model                          |       size |     params | backend    | ngl |       fitt |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | CUDA       |  -1 |       1024 |           pp512 |     1667.46 ± 594.20 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | CUDA       |  -1 |       1024 |           tg128 |         92.38 ± 2.08 |

build: 80d05b1 (1)
Finished with result: success
Main processes terminated with: code=exited/status=0
Service runtime: 57.668s
CPU time consumed: 1min 991ms
Memory peak: 256.0K
Memory swap peak: 0B
