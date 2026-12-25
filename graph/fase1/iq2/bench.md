>> m-iq2-bench: systemd-run --user --pipe --wait --collect -p MemoryHigh=22G -p MemoryMax=25G --working-directory=/home/moco/qwen4/eval /home/moco/qwen4/llama.cpp/build/bin/llama-bench -m /home/moco/qwen4/gguf/qwen4-IQ2_XXS.gguf -fitt 1024 -p 512 -n 128 -r 3 -o md
Running as unit: run-u7.service; invocation ID: 9530dfb7bb6146deb28327008503d216
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 16283 MiB):
  Device 0: NVIDIA GeForce RTX 5060 Ti, compute capability 12.0, VMM: yes, VRAM: 16283 MiB
| model                          |       size |     params | backend    | ngl |       fitt |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  20.19 GiB |    56.38 B | CUDA       |  -1 |       1024 |           pp512 |     1711.40 ± 576.55 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  20.19 GiB |    56.38 B | CUDA       |  -1 |       1024 |           tg128 |        108.64 ± 2.51 |

build: 80d05b1 (1)
Finished with result: success
Main processes terminated with: code=exited/status=0
Service runtime: 47.057s
CPU time consumed: 46.603s
Memory peak: 512.0K
Memory swap peak: 0B
