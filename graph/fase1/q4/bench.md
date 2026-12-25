>> m-q4-bench: systemd-run --user --pipe --wait --collect -p MemoryHigh=22G -p MemoryMax=25G --working-directory=/home/moco/qwen4/eval /home/moco/qwen4/llama.cpp/build/bin/llama-bench -m /home/moco/qwen4/gguf/qwen4-Q4_K_M.gguf -fitt 1024 -p 512 -n 128 -r 3 -o md
Running as unit: run-u5.service; invocation ID: 7efbe59344294ca2833267b82fe1485a
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 16283 MiB):
  Device 0: NVIDIA GeForce RTX 5060 Ti, compute capability 12.0, VMM: yes, VRAM: 16283 MiB
| model                          |       size |     params | backend    | ngl |       fitt |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  33.59 GiB |    56.38 B | CUDA       |  -1 |       1024 |           pp512 |       189.15 ± 61.48 |
| qwen4exp 35B.A3B Q4_K - Medium |  33.59 GiB |    56.38 B | CUDA       |  -1 |       1024 |           tg128 |        28.53 ± 10.17 |

build: 80d05b1 (1)
Finished with result: success
Main processes terminated with: code=exited/status=0
Service runtime: 1min 47.130s
CPU time consumed: 2min 53.258s
Memory peak: 304.0K
Memory swap peak: 0B
