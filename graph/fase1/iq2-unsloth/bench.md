>> m-iq2-unsloth-bench: systemd-run --user --pipe --wait --collect -p MemoryHigh=22G -p MemoryMax=25G --working-directory=/home/moco/qwen4/eval /home/moco/qwen4/llama.cpp/build/bin/llama-bench -m /home/moco/qwen4/gguf/control-unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -fitt 1024 -p 512 -n 128 -r 3 -o md
Running as unit: run-u9.service; invocation ID: d97dbbe41b1346d180b70aad32934744
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 16283 MiB):
  Device 0: NVIDIA GeForce RTX 5060 Ti, compute capability 12.0, VMM: yes, VRAM: 16283 MiB
| model                          |       size |     params | backend    | ngl |       fitt |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | CUDA       |  -1 |       1024 |           pp512 |     1315.26 ± 323.19 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | CUDA       |  -1 |       1024 |           tg128 |         88.25 ± 3.16 |

build: 80d05b1 (1)
Finished with result: success
Main processes terminated with: code=exited/status=0
Service runtime: 1min 26.766s
CPU time consumed: 1min 28.748s
Memory peak: 256.0K
Memory swap peak: 0B
