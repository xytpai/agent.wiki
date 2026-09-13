```
==== SYSTEM ==== MODEL_NAME:gpt-6-astra REASONING_EFFORT:high

context_usage: 3.321 K
<|thought|>先确认 GPU 型号、ROCm/FlyDSL、基准代码和 profiling 工具是否可用；理论峰值必须对应实际硬件，后续只用实测数据画 TFLOPS 对比图，不把估算当跑分。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
pwd; ls -la; uname -a
command -v python python3 rocminfo rocm-smi amd-smi hipcc rocprof rocprofv2 rocprofv3 nvidia-smi || true
ls -ld /opt/rocm* /dev/kfd /dev/dri 2>/dev/null || true
python - <<'PY'
import sys, importlib.util, os
print("Python:", sys.version)
for name in ["torch", "flydsl", "triton", "matplotlib", "numpy"]:
    spec = importlib.util.find_spec(name)
    print(name, spec.origin if spec else "NOT INSTALLED")
try:
    import torch
    print("Torch:",torch.__version__, "HIP:",torch.version.hip,"CUDA:",torch.version.cuda)
    print("GPU available:",torch.cuda.is_available(), "count:",torch.cuda.device_count())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(i, torch.cuda.get_device_properties(i))
except Exception as e:
    print(type(e).__name__, str(e))
print("Relevant env:", {k:v for k,v in os.environ.items() if any(x in k for x in ["ROCM","HIP_","CUDA","GPU","WORKSPACE"])})
PY
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
/home/yuxu/experiments/agent
total 7
drwxr-xr-x 2 root root 4096 Sep 13 07:12 .
drwxr-xr-x 2 root root 4096 Sep 13 07:07 ..
drwxr-xr-x 2 root root 4096 Sep 13 07:07 .git
-rw-r--r-- 1 root root 2076 Sep 13 07:07 .gitignore
-rw-r--r-- 1 root root 1065 Sep 13 07:07 LICENSE
-rw-r--r-- 1 root root  502 Sep 13 07:07 README.md
drwxr-xr-x 2 root root 4096 Sep 13 07:12 core
-rw-r--r-- 1 root root  344 Sep 13 07:13 input.txt
-rw-r--r-- 1 root root 1335 Sep 13 07:13 log
-rw-r--r-- 1 root root   17 Sep 13 07:07 requirements.txt
drwxr-xr-x 2 root root 4096 Sep 13 07:07 skills
drwxr-xr-x 2 root root 4096 Sep 13 07:12 temp
Linux mi355-gpu-45 6.8.0-65-generic #68~22.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Jul 15 18:06:34 UTC 2 x86_64 x86_64 x86_64 GNU/Linux
/opt/venv/bin/python
/opt/venv/bin/python3
/opt/rocm/bin/rocminfo
/opt/rocm/bin/rocm-smi
/opt/rocm/bin/amd-smi
/opt/rocm/bin/hipcc
/opt/rocm/bin/rocprof
/opt/rocm/bin/rocprofv2
/opt/rocm/bin/rocprofv3
drwxr-xr-x 2 root   root      2620 Sep  3 02:28 /dev/dri
crw-rw-rw- 1 nobody nogroup 510, 0 Jul 29 16:04 /dev/kfd
lrwxrwxrwx 1 root   root        22 May 28 20:56 /opt/rocm -> /etc/alternatives/rocm
drwxr-xr-x 1 root   root        97 May 28 20:56 /opt/rocm-7.2.4
Python: 3.12.3 (main, Mar 23 2026, 19:04:32) [GCC 13.3.0]
torch /home/yuxu/pytorch/torch/__init__.py
flydsl /opt/venv/lib/python3.12/site-packages/flydsl/__init__.py
triton /opt/venv/lib/python3.12/site-packages/triton/__init__.py
matplotlib /opt/venv/lib/python3.12/site-packages/matplotlib/__init__.py
numpy /opt/venv/lib/python3.12/site-packages/numpy/__init__.py
Torch: 2.15.0a0+git9553043 HIP: 7.2.53211 CUDA: None
GPU available: True count: 1
0 _CudaDeviceProperties(name='AMD Radeon Graphics', major=9, minor=5, gcnArchName='gfx950:sramecc+:xnack-', total_memory=294896MB, multi_processor_count=256, uuid=35386564-3762-3334-6661-356266313863, pci_bus_id=21, pci_device_id=0, pci_domain_id=0, L2_cache_size=4MB)
Relevant env: {'HIP_VISIBLE_DEVICES': '3', 'PYTORCH_ROCM_ARCH': 'gfx942;gfx950', 'GPU_ARCH_LIST': 'gfx942;gfx950'}
stderr:
[empty]<\observation|>

<|thought|>环境是支持原生 MXFP8 的 gfx950（MI350 系列），FlyDSL 和 ROCm profiler 均已安装。接下来定位现成的 FlyDSL MXFP8 原语、CK/Torch 路径及 Thread Trace 用法，明确数据格式和公平计时口径。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
cat README.md
find skills -maxdepth 3 -type f
python - <<'PY'
import flydsl, pathlib, torch
p=pathlib.Path(flydsl.__file__).parent
print("FLYDSL",p)
print(torch._scaled_mm.__doc__)
print("scaled operators:",[x for x in dir(torch.ops.aten) if "scaled" in x])
PY
ls -la /home/yuxu /opt /opt/rocm/share
find /home /opt -maxdepth 4 -iname '*flydsl*' -o -iname '*composable*' -o -iname '*mxfp8*' 2>/dev/null | head -100
/opt/rocm/bin/rocprofv3 --help | head -100
/opt/rocm/bin/rocm-smi --showproductname --showclocks --showmeminfo vram
curl -IL --max-time 20 https://github.com/ROCm/FlyDSL 2>&1 | head -20
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
## Agent

A lightweight ReAct agent that combines language models with tool execution to tackle tasks through iterative reasoning and action, with persistent conversation history.

### Backend Test

```
export BASE_URL=${YOUR_LLM_GATEWAY_URL}
export API_KEY=${YOUR_LLM_GATEWAY_API_KEY}
export MODEL_NAME=${YOUR_LLM_MODEL_NAME}
export REASONING_EFFORT=high

python core/backends.py "Introduce yourself"
```

### Run agent

```bash
python core/agent.py --input=input.txt --history=new 2>&1 | tee log
```
skills/gateway-bridge.md
skills/gpu-gemm-optimization/SKILL.md
skills/gpu-gemm-optimization/examples/scaled_gemm_adapter.py
skills/gpu-gemm-optimization/references/asm-ir.md
skills/gpu-gemm-optimization/references/case-data.json
skills/gpu-gemm-optimization/references/case-studies.md
skills/gpu-gemm-optimization/references/correctness.md
skills/gpu-gemm-optimization/references/measurement.md
skills/gpu-gemm-optimization/references/optimization-playbook.md
skills/gpu-gemm-optimization/references/report-template.md
skills/gpu-gemm-optimization/references/trace-counters.md
skills/gpu-gemm-optimization/scripts/README.md
skills/gpu-gemm-optimization/scripts/asm_summary.py
skills/gpu-gemm-optimization/scripts/benchmark_ab.py
skills/gpu-gemm-optimization/scripts/counter_summary.py
skills/gpu-gemm-optimization/tests/test_tools.py
skills/gpu-gemm-optimization.md
FLYDSL /opt/venv/lib/python3.12/site-packages/flydsl
None
scaled operators: ['_scaled_dot_product_attention_math_for_mps', '_scaled_dot_product_cudnn_attention', '_scaled_dot_product_cudnn_attention_backward', '_scaled_dot_product_efficient_attention', '_scaled_dot_product_efficient_attention_backward', '_scaled_dot_product_flash_attention', '_scaled_dot_product_flash_attention_backward', '_scaled_dot_product_flash_attention_for_cpu', '_scaled_dot_product_flash_attention_for_cpu_backward', '_scaled_dot_product_fused_attention_overrideable', '_scaled_dot_product_fused_attention_overrideable_backward', '_scaled_grouped_mm', '_scaled_grouped_mm_v2', '_scaled_mm', '_scaled_mm_v2', 'special_scaled_modified_bessel_k0', 'special_scaled_modified_bessel_k1']
/home/yuxu:
total 173
drwxrwxr-x 2 root root  4096 Sep 13 07:07 .
drwxr-xr-x 1 root root    26 Sep  3 02:28 ..
drwxr-xr-x 2 root root  4096 Jul 13 03:44 .pytest_cache
drwxr-xr-x 2 root root  4096 Apr 29 02:46 .ssh
drwxr-xr-x 2 root root  4096 Aug 28 06:12 ATOM
drwxr-xr-x 2 root root  4096 Aug 20 09:29 FlyDSL
drwxr-xr-x 2 root root  4096 Aug 27 04:15 PeakGemm
drwxr-xr-x 2 root root  4096 Sep 10 03:57 agent
drwxr-xr-x 2 root root  4096 Sep  3 08:40 aiter
-rw-r--r-- 1 root root  2176 Jun  5 07:00 bench.sh
-rw-rw-r-- 1 root root  8946 Jul 23 03:50 benchmark_inductor_gemm_backends.py
-rw-r--r-- 1 root root   523 May 29 06:02 curl.sh
-rw-r--r-- 1 root root   415 Apr 29 11:07 debug.sh
-rw-r--r-- 1 root root 10120 May 29 08:51 dsv3.csv
-rw-r--r-- 1 root root   908 Sep 11 11:02 env.sh
drwxr-xr-x 2 root root  4096 Aug 28 09:13 eval_out-tta1J8
-rw-r--r-- 1 root root  1007 May 29 05:52 evaluate.sh
drwxr-xr-x 2 root root  4096 Aug 12 09:07 exp
drwxr-xr-x 2 root root  4096 Sep 13 07:07 experiments
drwxr-xr-x 2 root root  4096 Sep 13 06:18 flydsl-examples
drwxr-xr-x 2 root root  4096 Aug 19 09:51 gpt-go
-rw-rw-r-- 1 root root 16283 Jun  5 06:20 gptoss_debug_log.txt
-rw-rw-r-- 1 root root    51 Apr 29 02:30 into_docker.sh
-rw-rw-r-- 1 root root    36 May 10 01:46 jump.sh
drwxr-xr-x 2 root root  4096 Aug 19 03:40 llvm-project
-rw-r--r-- 1 root root 37713 Sep  3 02:43 lm_eval.log
-rw-r--r-- 1 root root   695 Aug 25 02:38 log
drwxr-xr-x 2 root root  4096 Jun 17 06:47 minimax
drwxr-xr-x 2 root root  4096 Jun 25 08:43 minimax_m3
-rw-rw-r-- 1 root root 11387 Jul 24 08:51 new_benchmark.py
drwxr-xr-x 2 root root  4096 Jul 14 09:24 old__
drwxr-xr-x 2 root root  4096 Sep  3 05:05 pytorch
drwxrwxr-x 2 root root  4096 Sep  8 06:57 pytorch-fusion-bench
-rw-rw-r-- 1 root root    45 Apr 29 02:37 rm_docker.sh
drwxr-xr-x 2 root root  4096 Jun 26 16:40 rocJPEG
drwxr-xr-x 2 root root  4096 Jun  9 08:46 rocm-blogs-internal
drwxr-xr-x 2 root root  4096 Aug 15 04:02 rocm-systems-decoder
-rw-rw-r-- 1 root root   774 Sep  3 02:25 run_docker_atom.sh
-rw-r--r-- 1 root root   399 Jun 13 03:27 run_docker_rocjpeg.sh
-rw-rw-r-- 1 root root   291 May 21 15:20 serve_dsv4.sh
-rw-rw-r-- 1 root root   152 Aug 28 03:04 serve_env.sh
-rw-rw-r-- 1 root root   674 Aug 24 17:28 serve_gptoss.sh
-rw-r--r-- 1 root root   937 May 23 03:04 serve_qwen_next.sh
-rw-r--r-- 1 root root 74693 Sep  3 02:12 server-glm52-mtp3-synth-c8.log
-rw-r--r-- 1 root root  2588 Aug 28 08:43 temp
drwxr-xr-x 2 root root  4096 Sep  3 02:44 trace
drwxr-xr-x 2 root root  4096 Aug  6 07:14 upstream
drwxr-xr-x 2 root root  4096 Jun 27 08:52 vision
drwxrwxr-x 2 root root  4096 Jun  8 07:54 workspace

/opt:
total 8
drwxr-xr-x  1 root root   48 Sep  2 14:42 .
dr-xr-xr-x  1 root root  187 Sep  3 02:28 ..
drwxr-xr-x 21 root root 4096 Sep  2 14:42 LMCache
drwxr-xr-x 15 root root 4096 Sep  2 14:42 aiperf
lrwxrwxrwx  1 root root   22 May 28 20:56 rocm -> /etc/alternatives/rocm
drwxr-xr-x  1 root root   97 May 28 20:56 rocm-7.2.4
drwxr-xr-x  1 root root  106 Sep  3 04:30 venv

/opt/rocm/share:
total 8
drwxr-xr-x 1 root root   31 Sep  3 05:00 .
drwxr-xr-x 1 root root   97 May 28 20:56 ..
drwxr-xr-x 1 root root   54 May 28 20:56 amd_smi
drwxr-xr-x 1 root root   26 Sep  2 14:47 doc
drwxr-xr-x 3 root root   48 May 28 20:55 hip
drwxr-xr-x 2 root root   38 May 28 20:56 hipfort
drwxr-xr-x 6 root root   96 May 28 20:56 html
drwxr-xr-x 3 root root   28 May 28 20:56 info
drwxr-xr-x 4 root root   42 May 28 20:56 man
drwxr-xr-x 3 root root   24 May 28 20:56 miopen
drwxr-xr-x 7 root root  166 May 28 20:56 modulefiles
drwxr-xr-x 3 root root   30 May 28 20:56 openmp-extras
drwxr-xr-x 2 root root   35 May 28 20:56 pkgconfig
drwxr-xr-x 4 root root  128 Sep  2 14:47 rccl
drwxr-xr-x 2 root root   59 May 28 20:55 rdhc
drwxr-xr-x 4 root root   48 May 28 20:56 rocgdb
drwxr-xr-x 3 root root   27 May 28 20:56 rocm
drwxr-xr-x 3 root root   27 May 28 20:56 rocmcmakebuildtools
drwxr-xr-x 3 root root   28 May 28 20:56 rocprofiler
drwxr-xr-x 4 root root   51 May 28 20:56 rocprofiler-compute
drwxr-xr-x 2 root root   34 May 28 20:55 rocprofiler-register
drwxr-xr-x 3 root root 4096 May 28 20:56 rocprofiler-sdk
drwxr-xr-x 2 root root 4096 May 28 20:56 rocprofiler-sdk-rocpd
drwxr-xr-x 2 root root   34 May 28 20:56 rocprofiler-sdk-roctx
drwxr-xr-x 2 root root   58 May 28 20:56 rocprofiler-systems
/home/yuxu/FlyDSL
/home/yuxu/FlyDSL/cmake/FlyDSLBackends.cmake
/home/yuxu/FlyDSL/include/flydsl
/home/yuxu/FlyDSL/include/flydsl-c
/home/yuxu/FlyDSL/python/flydsl
/home/yuxu/FlyDSL/python/flydsl.egg-info
/home/yuxu/FlyDSL/python/mlir_flydsl
/home/yuxu/FlyDSL/tools/flydsl-lsp-server
/home/yuxu/agent/temp/flydsl22.jsonl
/home/yuxu/agent/temp/mxfp8.jsonl
/home/yuxu/agent/temp/mxfp8_opt2.jsonl
/home/yuxu/aiter/3rdparty/composable_kernel
/home/yuxu/aiter/op_tests/flydsl_tests
/home/yuxu/aiter/op_tests/test_flydsl_batched_gemm.py
/home/yuxu/aiter/op_tests/test_flydsl_compress_attn.py
/home/yuxu/aiter/op_tests/test_flydsl_dcp_topk_merge.py
/home/yuxu/aiter/op_tests/test_flydsl_grouped_gemm_gfx1250.py
/home/yuxu/aiter/op_tests/test_flydsl_hgemm.py
/home/yuxu/aiter/op_tests/test_flydsl_linear_attention.py
/home/yuxu/aiter/op_tests/test_flydsl_linear_attention_prefill.py
/home/yuxu/aiter/op_tests/test_flydsl_mla_reduce.py
/home/yuxu/aiter/op_tests/test_flydsl_moe_aux.py
/home/yuxu/aiter/op_tests/test_flydsl_pa_mqa_logits_fp4.py
/home/yuxu/aiter/op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py
/home/yuxu/aiter/op_tests/test_flydsl_qk_norm_rope_quant.py
/home/yuxu/aiter/op_tests/test_fmha_fwd_mxfp8_asm.py
/home/yuxu/aiter/op_tests/test_mha_flydsl_varlen.py
/home/yuxu/aiter/op_tests/test_moe_mxfp8_passthrough.py
/home/yuxu/aiter/op_tests/test_mxfp8fp4gemm.py
/home/yuxu/exp/flydsl-examples
/home/yuxu/flydsl-examples
/home/yuxu/llvm-project/build-flydsl
/home/yuxu/minimax_m3/m3-mxfp8-accuracy.log
/home/yuxu/minimax_m3/m3-mxfp8-server-tp4.log
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-041615.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-042026.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-042334.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-044318.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-045427.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-050018.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-050601.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-060759.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-061522.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-063553.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-064440.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-072857.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-073237.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-073826.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-074146.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-074839.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-075305.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-075842.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-080711.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-081238.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-082138.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-082437.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-082932.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-084051.json
/home/yuxu/minimax_m3/vllm-infqps-concurrency16-MiniMax-M3-MXFP8-20260625-084355.json
/home/yuxu/pytorch/third_party/composable_kernel
/home/yuxu/pytorch-fusion-bench/third_party/composable_kernel
/home/yuxu/upstream/FlyDSL
/home/yuxu/workspace/prof/bf16_tuned_flydsl.csv
/opt/rocm-7.2.4/lib/cmake/composable_kernel
/opt/rocm-7.2.4/share/doc/composablekernel
usage: rocprofv3 [options] -- <application> [application options]

ROCProfilerV3 Run Script

options:
  -h, --help                            show this help message and exit
  -v, --version                         Print the version information and exit

I/O options:
  -i INPUT, --input INPUT               Input file for run configuration (JSON or YAML) or counter collection (TXT)
  -o OUTPUT_FILE, --output-file OUTPUT_FILE
                                        For the output file name. If nothing specified default path is `%hostname%/%pid%`
  -d OUTPUT_DIRECTORY, --output-directory OUTPUT_DIRECTORY
                                        For adding output path where the output files will be saved. If nothing specified default path is `%hostname%/%pid%`
  -f {csv,json,pftrace,otf2,rocpd} [{csv,json,pftrace,otf2,rocpd} ...], --output-format {csv,json,pftrace,otf2,rocpd} [{csv,json,pftrace,otf2,rocpd} ...]
                                        For adding output format (supported formats: csv, json, pftrace, otf2, rocpd)
  --output-config [BOOL]                Generate a output file of the rocprofv3 configuration, e.g. out_config.json
  --log-level {fatal,error,warning,info,trace,env,config}
                                        Set the desired log level
  -E EXTRA_COUNTERS, --extra-counters EXTRA_COUNTERS
                                        Path to YAML file containing extra counter definitions

Aggregate tracing options:
  -r [BOOL], --runtime-trace [BOOL]     Collect tracing data for HIP runtime API, Marker (ROCTx) API, RCCL API, rocDecode API, rocJPEG API, Memory operations (copies, scratch, and allocation), and Kernel dispatches. Similar to --sys-trace but without tracing HIP compiler API and the underlying HSA API.
  -s [BOOL], --sys-trace [BOOL]         Collect tracing data for HIP API, HSA API, Marker (ROCTx) API, RCCL API, rocDecode API, rocJPEG API, Memory operations (copies, scratch, and allocations), and Kernel dispatches.

Basic tracing options:
  --hip-trace [BOOL]                    Combination of --hip-runtime-trace and --hip-compiler-trace. This option only enables the tracing of the HIP API. Unlike previous iterations of rocprof, this does not enable kernel tracing, memory copy tracing, etc
  --marker-trace [BOOL]                 For collecting Marker (ROCTx) Traces. Similar to --roctx-trace option in earlier rocprof versions but with improved ROCTx library with more features
  --kernel-trace [BOOL]                 For collecting Kernel Dispatch Traces
  --memory-copy-trace [BOOL]            For collecting Memory Copy Traces. This was part of HIP and HSA traces in previous rocprof versions but is now a separate option
  --memory-allocation-trace [BOOL]      For collecting Memory Allocation Traces. Displays starting address, allocation size, and agent where allocation occurred.
  --scratch-memory-trace [BOOL]         For collecting Scratch Memory operations Traces. Helps in determining scratch allocations and manage them efficiently
  --hsa-trace [BOOL]                    For collecting --hsa-core-trace, --hsa-amd-trace,--hsa-image-trace and --hsa-finalizer-trace. This option only enables the tracing of the HSA API. Unlike previous iterations of rocprof, this does not enable kernel tracing, memory copy tracing, etc
  --rccl-trace [BOOL]                   For collecting RCCL(ROCm Communication Collectives Library. Also pronounced as 'Rickle' ) Traces
  --kokkos-trace [BOOL]                 Enable built-in Kokkos Tools support (implies --marker-trace and --kernel-rename)
  --rocdecode-trace [BOOL]              For collecting rocDecode Traces
  --rocjpeg-trace [BOOL]                For collecting rocJPEG Traces

Granular tracing options:
  --hip-runtime-trace [BOOL]            For collecting HIP Runtime API Traces, e.g. public HIP API functions starting with 'hip' (i.e. hipSetDevice).
  --hip-compiler-trace [BOOL]           For collecting HIP Compiler generated code Traces, e.g. HIP API functions starting with '__hip' (i.e. __hipRegisterFatBinary).
  --hsa-core-trace [BOOL]               For collecting HSA API Traces (core API), e.g. HSA functions prefixed with only 'hsa_' (i.e. hsa_init).
  --hsa-amd-trace [BOOL]                For collecting HSA API Traces (AMD-extension API), e.g. HSA function prefixed with 'hsa_amd_' (i.e. hsa_amd_coherency_get_type).
  --hsa-image-trace [BOOL]              For collecting HSA API Traces (Image-extension API), e.g. HSA functions prefixed with only 'hsa_ext_image_' (i.e. hsa_ext_image_get_capability).
  --hsa-finalizer-trace [BOOL]          For collecting HSA API Traces (Finalizer-extension API), e.g. HSA functions prefixed with only 'hsa_ext_program_' (i.e. hsa_ext_program_create).

Counter collection options:
  --pmc [PMC ...]                       Specify Performance Monitoring Counters to collect(comma OR space separated in case of more than 1 counters). Note: job will fail if entire set of counters cannot be collected in single pass

PC sampling options:
  --pc-sampling-beta-enabled [BOOL]     enable pc sampling support; beta version
  --pc-sampling-unit {instructions,cycles,time}
  --pc-sampling-method {stochastic,host_trap}
  --pc-sampling-interval PC_SAMPLING_INTERVAL

Post-processing tracing options:
  --stats [BOOL]                        For collecting statistics of enabled tracing types. Must be combined with one or more tracing options. No default kernel stats unlike previous rocprof versions
  -S [BOOL], --summary [BOOL]           Output single summary of tracing data at the conclusion of the profiling session
  -D [BOOL], --summary-per-domain [BOOL]
                                        Output summary for each tracing domain at the conclusion of the profiling session
  --summary-groups REGULAR_EXPRESSION [REGULAR_EXPRESSION ...]
                                        Output a summary for each set of domains matching the regular expression, e.g. 'KERNEL_DISPATCH|MEMORY_COPY' will generate a summary from all the tracing data in the KERNEL_DISPATCH and MEMORY_COPY domains; '*._API' will generate a summary from all the tracing data in the HIP_API, HSA_API, and MARKER_API domains

Summary options:
  --summary-output-file SUMMARY_OUTPUT_FILE
                                        Output summary to a file, stdout, or stderr (default: stderr)
  -u {sec,msec,usec,nsec}, --summary-units {sec,msec,usec,nsec}
                                        Timing units for output summary

Kernel naming options:
  -M [BOOL], --mangled-kernels [BOOL]   Do not demangle the kernel names
  -T [BOOL], --truncate-kernels [BOOL]  Truncate the demangled kernel names. In earlier rocprof versions, this was known as --basenames [on/off]
  --kernel-rename [BOOL]                Use region names defined by roctxRangePush/roctxRangePop regions to rename the kernels. Known as --roctx-rename in earlier rocprof versions

Filtering options:
  --kernel-include-regex REGULAR_EXPRESSION
                                        Include the kernels matching this filter from counter-collection and thread-trace data (non-matching kernels will be excluded)
  --kernel-exclude-regex REGULAR_EXPRESSION
                                        Exclude the kernels matching this filter from counter-collection and thread-trace data (applied after --kernel-include-regex option)
  --kernel-iteration-range KERNEL_ITERATION_RANGE [KERNEL_ITERATION_RANGE ...]
                                        Iteration range
  -P (START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) [(START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) ...], --collection-period (START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) [(START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) ...]
                                        The times are specified in seconds by default, but the unit can be changed using the `--collection-period-unit` option. Start Delay Time is the time in seconds before the collection begins, Collection Time is the duration in seconds for which data is collected, and Rate is the number of times the cycle is repeated. A repeat of 0 indicates that the cycle will repeat indefinitely. Users can specify multiple configurations, each defined by a triplet in the format `start_delay:collection_time:repeat`
  --collection-period-unit {hour,min,sec,msec,usec,nsec}
                                        To change the unit used in `--collection-period` or `-P`, you can specify the desired unit using the `--collection-period-unit` option. The available units are `hour` for hours, `min` for minutes, `sec` for seconds, `msec` for milliseconds, `usec` for microseconds, and `nsec` for nanoseconds
  --selected-regions [BOOL]             If set, rocprofv3 will only profile regions of code surrounded by roctxProfilerResume(0) and roctxProfilerPause(0)

Perfetto-specific options:
  --perfetto-backend {inprocess,system}
                                        Perfetto data collection backend. 'system' mode requires starting traced and perfetto daemons
  --perfetto-buffer-size KB             Size of buffer for perfetto output in KB. default: 1 GB
  --perfetto-buffer-fill-policy {discard,ring_buffer}
                                        Policy for handling new records when perfetto has reached the buffer limit
  --perfetto-shmem-size-hint KB         Perfetto shared memory size hint in KB. default: 64 KB

Display options:
  -L [BOOL], --list-avail [BOOL]        List available PC sampling configurations and metrics for counter collection. Backed by a valid YAML file. In earlier rocprof versions, this was known as --list-basic, --list-derived and --list-counters
  --group-by-queue [BOOL]               For displaying the HIP streams that kernels and memory copy operations are submitted to rather than HSA queues.



============================ ROCm System Management Interface ============================
=============================== Current clock frequencies ================================
GPU[0]		: fclk clock level: 0: (1250Mhz)
GPU[0]		: mclk clock level: 0: (2000Mhz)
GPU[0]		: sclk clock level: 1: (158Mhz)
GPU[0]		: socclk clock level: S: (38Mhz)
GPU[1]		: fclk clock level: 0: (1250Mhz)
GPU[1]		: mclk clock level: 0: (2000Mhz)
GPU[1]		: sclk clock level: 1: (1376Mhz)
GPU[1]		: socclk clock level: S: (38Mhz)
GPU[2]		: fclk clock level: 0: (1250Mhz)
GPU[2]		: mclk clock level: 0: (2000Mhz)
GPU[2]		: sclk clock level: 1: (158Mhz)
GPU[2]		: socclk clock level: S: (38Mhz)
GPU[3]		: fclk clock level: 0: (1250Mhz)
GPU[3]		: mclk clock level: 0: (2000Mhz)
GPU[3]		: sclk clock level: 1: (157Mhz)
GPU[3]		: socclk clock level: S: (38Mhz)
GPU[4]		: fclk clock level: 0: (1250Mhz)
GPU[4]		: mclk clock level: 0: (2000Mhz)
GPU[4]		: sclk clock level: 1: (157Mhz)
GPU[4]		: socclk clock level: S: (38Mhz)
GPU[5]		: fclk clock level: 0: (1250Mhz)
GPU[5]		: mclk clock level: 0: (2000Mhz)
GPU[5]		: sclk clock level: 1: (158Mhz)
GPU[5]		: socclk clock level: S: (38Mhz)
GPU[6]		: fclk clock level: 0: (1250Mhz)
GPU[6]		: mclk clock level: 0: (2000Mhz)
GPU[6]		: sclk clock level: 1: (157Mhz)
GPU[6]		: socclk clock level: S: (38Mhz)
GPU[7]		: fclk clock level: 0: (1250Mhz)
GPU[7]		: mclk clock level: 0: (2000Mhz)
GPU[7]		: sclk clock level: 1: (157Mhz)
GPU[7]		: socclk clock level: S: (38Mhz)
==========================================================================================
================================== Memory Usage (Bytes) ==================================
GPU[0]		: VRAM Total Memory (B): 309220868096
GPU[0]		: VRAM Total Used Memory (B): 297947136
GPU[1]		: VRAM Total Memory (B): 309220868096
GPU[1]		: VRAM Total Used Memory (B): 1211604992
GPU[2]		: VRAM Total Memory (B): 309220868096
GPU[2]		: VRAM Total Used Memory (B): 297947136
GPU[3]		: VRAM Total Memory (B): 309220868096
GPU[3]		: VRAM Total Used Memory (B): 297947136
GPU[4]		: VRAM Total Memory (B): 309220868096
GPU[4]		: VRAM Total Used Memory (B): 297955328
GPU[5]		: VRAM Total Memory (B): 309220868096
GPU[5]		: VRAM Total Used Memory (B): 297951232
GPU[6]		: VRAM Total Memory (B): 309220868096
GPU[6]		: VRAM Total Used Memory (B): 297959424
GPU[7]		: VRAM Total Memory (B): 309220868096
GPU[7]		: VRAM Total Used Memory (B): 297959424
==========================================================================================
====================================== Product Info ======================================
GPU[0]		: Card Series: 		AMD Radeon Graphics
GPU[0]		: Card Model: 		0x75a3
GPU[0]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[0]		: Card SKU: 		N/A
GPU[0]		: Subsystem ID: 	0x75a3
GPU[0]		: Device Rev: 		0x00
GPU[0]		: Node ID: 		3
GPU[0]		: GUID: 		42583
GPU[0]		: GFX Version: 		gfx950
GPU[1]		: Card Series: 		AMD Radeon Graphics
GPU[1]		: Card Model: 		0x75a3
GPU[1]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[1]		: Card SKU: 		N/A
GPU[1]		: Subsystem ID: 	0x75a3
GPU[1]		: Device Rev: 		0x00
GPU[1]		: Node ID: 		5
GPU[1]		: GUID: 		27226
GPU[1]		: GFX Version: 		gfx950
GPU[2]		: Card Series: 		AMD Radeon Graphics
GPU[2]		: Card Model: 		0x75a3
GPU[2]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[2]		: Card SKU: 		N/A
GPU[2]		: Subsystem ID: 	0x75a3
GPU[2]		: Device Rev: 		0x00
GPU[2]		: Node ID: 		4
GPU[2]		: GUID: 		36479
GPU[2]		: GFX Version: 		gfx950
GPU[3]		: Card Series: 		AMD Radeon Graphics
GPU[3]		: Card Model: 		0x75a3
GPU[3]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[3]		: Card SKU: 		N/A
GPU[3]		: Subsystem ID: 	0x75a3
GPU[3]		: Device Rev: 		0x00
GPU[3]		: Node ID: 		2
GPU[3]		: GUID: 		17010
GPU[3]		: GFX Version: 		gfx950
GPU[4]		: Card Series: 		AMD Radeon Graphics
GPU[4]		: Card Model: 		0x75a3
GPU[4]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[4]		: Card SKU: 		N/A
GPU[4]		: Subsystem ID: 	0x75a3
GPU[4]		: Device Rev: 		0x00
GPU[4]		: Node ID: 		7
GPU[4]		: GUID: 		1590
GPU[4]		: GFX Version: 		gfx950
GPU[5]		: Card Series: 		AMD Radeon Graphics
GPU[5]		: Card Model: 		0x75a3
GPU[5]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[5]		: Card SKU: 		N/A
GPU[5]		: Subsystem ID: 	0x75a3
GPU[5]		: Device Rev: 		0x00
GPU[5]		: Node ID: 		9
GPU[5]		: GUID: 		51771
GPU[5]		: GFX Version: 		gfx950
GPU[6]		: Card Series: 		AMD Radeon Graphics
GPU[6]		: Card Model: 		0x75a3
GPU[6]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[6]		: Card SKU: 		N/A
GPU[6]		: Subsystem ID: 	0x75a3
GPU[6]		: Device Rev: 		0x00
GPU[6]		: Node ID: 		8
GPU[6]		: GUID: 		11806
GPU[6]		: GFX Version: 		gfx950
GPU[7]		: Card Series: 		AMD Radeon Graphics
GPU[7]		: Card Model: 		0x75a3
GPU[7]		: Card Vendor: 		Advanced Micro Devices, Inc. [AMD/ATI]
GPU[7]		: Card SKU: 		N/A
GPU[7]		: Subsystem ID: 	0x75a3
GPU[7]		: Device Rev: 		0x00
GPU[7]		: Node ID: 		6
GPU[7]		: GUID: 		57875
GPU[7]		: GFX Version: 		gfx950
==========================================================================================
================================== End of ROCm SMI Log ===================================
  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                 Dload  Upload   Total   Spent    Left  Speed

  0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0
  0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0
  0     0    0     0    0     0      0      0 --:--:--  0:00:01 --:--:--     0HTTP/1.1 200 Connection established
Proxy-agent: tinyproxy

HTTP/2 200 
date: Sun, 13 Sep 2026 07:13:59 GMT
content-type: text/html; charset=utf-8
vary: X-PJAX, X-PJAX-Container, Turbo-Visit, Turbo-Frame, X-Requested-With, X-GitHub-Client-Version, Sec-Fetch-Site,Accept-Encoding, Accept, X-Requested-With
etag: W/"bd40202673b7bbbddd7af4bb05083573"
cache-control: max-age=0, private, must-revalidate
strict-transport-security: max-age=31536000; includeSubdomains; preload
x-frame-options: deny
x-content-type-options: nosniff
x-xss-protection: 0
referrer-policy: no-referrer-when-downgrade
content-security-policy: default-src 'none'; base-uri 'self'; child-src github.githubassets.com github.com/assets-cdn/worker/ github.com/assets/ gist.github.com/assets-cdn/worker/; connect-src 'self' uploads.github.com www.githubstatus.com collector.github.com raw.githubusercontent.com api.github.com github-cloud.s3.amazonaws.com github-production-repository-file-5c1aeb.s3.amazonaws.com github-production-upload-manifest-file-7fdce7.s3.amazonaws.com github-production-user-asset-6210df.s3.amazonaws.com *.rel.tunnels.api.visualstudio.com wss://*.rel.tunnels.api.visualstudio.com github.githubassets.com objects-origin.githubusercontent.com copilot-proxy.githubusercontent.com proxy.individual.githubcopilot.com proxy.business.githubcopilot.com proxy.enterprise.githubcopilot.com *.actions.githubusercontent.com wss://*.actions.githubusercontent.com productionresultssa0.blob.core.windows.net productionresultssa1.blob.core.windows.net productionresultssa2.blob.core.windows.net productionresultssa3.blob.core.windows.net productionresultssa4.blob.core.windows.net productionresultssa5.blob.core.windows.net productionresultssa6.blob.core.windows.net productionresultssa7.blob.core.windows.net productionresultssa8.blob.core.windows.net productionresultssa9.blob.core.windows.net productionresultssa10.blob.core.windows.net productionresultssa11.blob.core.windows.net productionresultssa12.blob.core.windows.net productionresultssa13.blob.core.windows.net productionresultssa14.blob.core.windows.net productionresultssa15.blob.core.windows.net productionresultssa16.blob.core.windows.net productionresultssa17.blob.core.windows.net productionresultssa18.blob.core.windows.net productionresultssa19.blob.core.windows.net github-production-repository-image-32fea6.s3.amazonaws.com github-production-release-asset-2e65be.s3.amazonaws.com insights.github.com wss://alive.github.com wss://alive-staging.github.com api.githubcopilot.com api.individual.githubcopilot.com api.business.githubcopilot.com api.enterprise.githubcopilot.com wss://production-copilot-host.webpubsub.azure.com; font-src github.githubassets.com; form-action 'self' github.com gist.github.com copilot-workspace.githubnext.com objects-origin.githubusercontent.com; frame-ancestors 'none'; frame-src viewscreen.githubusercontent.com notebooks.githubusercontent.com; img-src 'self' data: blob: github.githubassets.com media.githubusercontent.com camo.githubusercontent.com identicons.github.com avatars.githubusercontent.com private-avatars.githubusercontent.com github-cloud.s3.amazonaws.com objects.githubusercontent.com release-assets.githubusercontent.com secured-user-images.githubusercontent.com user-images.githubusercontent.com private-user-images.githubusercontent.com opengraph.githubassets.com repository-images.githubusercontent.com marketplace-screenshots.githubusercontent.com copilotprodattachments.blob.core.windows.net/github-production-copilot-attachments/ github-production-user-asset-6210df.s3.amazonaws.com customer-stories-feed.github.com spotlights-feed.github.com explore-feed.github.com objects-origin.githubusercontent.com *.githubusercontent.com; manifest-src 'self'; media-src github.com user-images.githubusercontent.com secured-user-images.githubusercontent.com private-user-images.githubusercontent.com github-production-user-asset-6210df.s3.amazonaws.com gist.github.com github.githubassets.com; script-src github.githubassets.com 'sha256-tSjmyPUky1KbRZ0fw9VUil3wFEbeM82rtbJDygGJAXw='; style-src 
  0     0    0     0    0     0      0      0 --:--:--  0:00:01 --:--:--     0
'unsafe-inline' github.githubassets.com; upgrade-insecure-requests; worker-src github.githubassets.com github.com/assets-cdn/worker/ github.com/assets/ gist.github.com/assets-cdn/worker/
server: github.com
accept-ranges: bytes
stderr:
[empty]<\observation|>

<|thought|>工作区已有 GEMM 优化规范和 FlyDSL 示例，可复用其接口而重新实测。本次按“正确性基线 → tile/访存 → 流水调度 → trace 验证”推进，并保留每阶段源码、原始计时和图表。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
cat skills/gpu-gemm-optimization/SKILL.md
cat skills/gpu-gemm-optimization/references/{measurement,trace-counters,asm-ir}.md
find /home/yuxu/flydsl-examples -maxdepth 3 -type f | head -90
find /home/yuxu/FlyDSL /home/yuxu/flydsl-examples /home/yuxu/aiter -iname '*mxfp8*' -o -iname '*scaled*gemm*' | head -90
sed -n '1,200p' /home/yuxu/aiter/op_tests/test_mxfp8fp4gemm.py
/opt/rocm/bin/rocprofv3 --help | tail -100
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
---
name: gpu-gemm-optimization
description: Optimize and root-cause GPU GEMM kernels with a reproducible baseline, IR/ASM inspection, ROCm trace and hardware counters, controlled ablations, and correctness/performance gates. Use for FlyDSL, gfx950 FP8/BF16/FP16 GEMM, HTI, full-tile, split-K, slice-K, layout/swizzle, pipelining, or regression-free refactors.
---

# GPU/GEMM 优化 Skill

## 触发条件

用户要求：优化 kernel、解释性能差距、分析 ASM/trace、调整 GEMM pipeline /
swizzle / MMA / epilogue、简化代码但不得退化，或补全相关回归测试。

以本仓库 FlyDSL + ROCm/gfx950 为主要实例。方法适用于其他 GPU；
**指令语义、bank 分组、计数器单位与同步规则必须按目标架构重新确认**。

## 必须遵守的工作规则

1. **先保存当前工作区**，不是默认用 `git HEAD` 作基线。不覆盖未提交改动，
   不删除用户缓存、不偷偷改 GPU clock，不擅自 commit/push。
2. 先确定算子契约和目标路径，禁止以降低精度、删布局、屏蔽 split-K、
   路由到另一个 kernel 或特化输入内容来伪装“优化”。
3. 所有“已测到”结论必须有命令、原始数据和版本记录。区分：
   **假设 / 证据支持 / 实验证实 / 尚未验证**。
4. 改动一项、测一项。优先查硬件计数器和指令，再做大规模调参；
   不连续堆十几个优化后反推根因。
5. 不能仅凭 Python 行数、VGPR 数、静态指令数或一次计时作结论。
6. 不为通过测试扩大误差阈值。已存在的 bug 单独记录；
   本次引入的 bug 必须修复/回滚，不可加 xfail 隐藏。
7. “无退化”只针对**实际测试的 shape、路径、精度和测量模式**。
   有短 K/小 M 回退必须列出来，而不是只展示 8192³。

## 完整 SOP（按顺序执行）

### 0. 确认契约和成功标准

- 数学式、输入/输出 dtype、accumulator 与 partial dtype、scale 语义、
  bias 的位置、layout/stride、对齐、K-tail。
- 模式：full-tile/HTI、MMA shape、stages、wave map、split-K/slice-K。
- 用户关心 kernel latency、Graph latency 还是 host/API 端到端 latency？
- 目标 shape、回归 shape、可接受误差、性能噪声容忍度和资源约束。
- 问清“老 kernel”指哪个当前文件/commit/config。同名 kernel 不一定同代码。

**输出**：contract + benchmark matrix + acceptance gates。

### 1. 保存环境与可回退基线

- `git status --short`；复制 kernel、共享 utils、tests、dispatch/policy。
- 记录 source SHA、git commit、dirty diff、Python/Torch/FlyDSL/LLVM/ROCm、
  GPU arch、可见设备到物理设备映射、clock/power/温度、并发任务。
- baseline/candidate 各用独立 JIT cache **和独立 IR dump 目录**。
- 涉及 shared utils/compiler 改动时，两份 module import 不算隔离：
  使用单独 worktree/源码快照/环境，确保 baseline 不 import candidate helper。

**输出**：manifest、不可变 baseline、复现命令。见 [测量协议](references/measurement.md)。

### 2. 复现差距并先通过基线正确性

- 同 GPU、同 shape/layout/stride/policy、同输入分布、同输出精度。
- preallocate → 首次编译/launch → 显式 warmup → 同步 → 计时。
- A/B 使用相同输入；保持 Graph、hot/rotary 模式一致。
- baseline 错误先列清；不要把错误的高速结果当优化目标。
- 不相同数学语义的两条路径只能比较各自算法，不是等价 A/B。

**门禁**：复现不了稳定差距，先修测量，不改 kernel。

### 3. 先分类瓶颈

- trace：host gap？多了 launch/copy/contiguous/alloc？隐式 synchronize？
  Graph 是否消除了用户真实关心的开销？
- launch：grid/wave/LDS 是否限制 occupancy？尾块浪费？小 M 并行度不足？
- kernel：计算吞吐、global memory、LDS bank conflict、寄存器 spill、
  指令 issue/依赖、barrier、epilogue？
- 固定 M/N 扫 K；固定 K 扫 M/N。K 斜率提示 steady-state，截距提示
  prologue/epilogue/launch，但 cache/occupancy 变化时不能机械线性归因。
- `2*M*N*K` 是标准 GEMM FLOPs；FP8 字节数、partial scratch、重复 tile
  加载和 cache reuse 要分别算。Roofline 是边界估计，不是根因证明。

**输出**：2–3 个可证伪假设，每个写“预计哪条指令/哪个 counter 怎样变”。

### 4. 建立源码 → IR → ASM 对应

依次查：
1. 实际 dispatch、grid/block、kernel symbol、MMA encoding。
2. LDS/VGPR/SGPR/scratch/spill，按架构分配粒度判 occupancy 档位。
3. prologue、主循环、remainder、drain、epilogue，标注回边和展开因子。
4. normalized per-K-tile 的 MFMA、LDS、DMA、VALU/SALU、wait/barrier。
5. lane 地址、copy/MMA layout、K packing、C-shuffle ownership 和依赖链。
6. 高层不同写法是否在 regmem-to-SSA 后变成同一机器代码。

使用 [ASM/IR 分析](references/asm-ir.md) 和 `scripts/asm_summary.py`。
脚本仅给**候选循环/统计**，不是反汇编器、CFG 或性能模型。

### 5. trace / 硬件计数器证实

- trace 用于 dispatch/host timeline；PMC 用于 kernel 内资源与 issue。
- 先查询本机可用工具/counter 与单位，再选少量可同时采集的 counter。
- 过滤目标 symbol/iteration；baseline/candidate 用相同 pass、workload、
  cache 条件、设备实例和 aggregate 方式。
- 对应假设选择 LDS、MFMA、VALU、wait、cache/DRAM 或 occupancy 指标。
- 不把 profiler 插桩耗时当最终性能，也不把等待计数直接换算为 wall time。
- 有需要且平台支持才用 PC sampling/thread trace 定位热点指令。

使用 [trace/PMC 分析](references/trace-counters.md) 和
`scripts/counter_summary.py`。

### 6. 单变量消融，找最小改动

记录每个实验：source diff、正确性、median/离散度、ISA/counter 变化。
先挑影响最大的原因修正，再处理次要原因；组合优化后做撤销其中一项的反证。

GEMM 优先级建议：
1. 错误 lane/K packing 与 LDS swizzle 组合。
2. 不必要 dtype/scale/MMA encoding、地址计算及寄存器搬运。
3. 真实 spill / occupancy cliff。
4. DMA batch、MMA traversal、load reuse 与 compiler scheduling。
5. stages/unroll/wave map、grouped block swizzle、split-K/slice-K。
6. epilogue vectorization/reuse/overlap；重验同步和 partial 精度。

**禁止凭收益推断机制**：更快 ≠ 已知为什么更快。
机制不清只能写经验优化，不能写 root cause。

### 7. 正确性与回归门禁

- 独立参考 + exact/binary-scale probes + 稠密随机检查。
- 覆盖 full/HTI、MMA、layouts、split/slice、bias/dtypes、pipeline 边界、
  tails、padded stride/offset、guard、stream/Graph、动态 cache 复用。
- 数值 oracle 区分真实输出 dtype 与 intermediate/atomic dtype。
- 对重排同步：stress、最小 K、跨 wave 数据交换、重复初始化/回收都要测。
- compiler abort 子进程隔离；timeout/非已知失败正常报错。
- 全新 JIT cache 完整测试；旧路径要求不动时比较 emitted code。

技巧与风险见 [GEMM 优化速查](references/optimization-playbook.md)。
使用 [正确性门禁](references/correctness.md)。
有相同 ISA 是很强的**设备代码**非回归证据，不代表 host/dispatch 无变化。

### 8. 最终性能验证

- no-profiler，同输入/内存模式、足量 warmup，交替顺序，多轮原始样本。
- 至少再开一轮独立运行；小于噪声的结果记为持平。
- 同时报告 primary shapes 和 short-K/small-M/rectangular/partial cases。
- 保留 baseline + candidate + 原 reference 三者，避免只和不稳定参考比。
- 回退要么修复/回滚，要么经用户接受后明确列为 tradeoff。

可用 `scripts/benchmark_ab.py`，配合 `examples/scaled_gemm_adapter.py`。
默认测 Graph；不能替代用户应用的端到端 benchmark。

### 9. 交付与停止条件

必须交付：
- 最小 patch，改变/未改变的模块和语义；
- 根因证据链（具体地址/指令/counter、单变量效果、排除项）；
- 正确性结果、known failures、性能表和 measurement protocol；
- baseline、manifest、raw JSON/CSV/ISA/trace、复现命令；
- 未验证项与退化，commit/push 状态。

使用 [报告模板](references/report-template.md)。
案例见 [本仓库历史实战](references/case-studies.md)。

## 何时暂停优化

- 设备繁忙/时钟漂移导致噪声大于差距 → 先建立可靠测量。
- 数学结果、同步或内存安全不确定 → 先验证，不继续比速度。
- 只有“代码更短”但无 codegen/计时证据 → 只能称重构。
- 已满足目标，后续只能大改或伤害其他路径 → 停止并报告 tradeoff。

## 文件索引

| 文件 | 用途 |
|---|---|
| `references/measurement.md` | 环境、baseline、Graph/rotary/端到端测量 |
| `references/asm-ir.md` | IR pass、ISA、循环、bank 地址和 barrier ledger |
| `references/trace-counters.md` | rocprofv3 trace/PMC 与解释边界 |
| `references/optimization-playbook.md` | 按瓶颈选择 GEMM 最小优化杠杆 |
| `references/correctness.md` | 全路径矩阵、精度、同步与负面测试 |
| `references/case-studies.md` | 历史消融与 bank-conflict / epilogue 案例 |
| `references/report-template.md` | 交付模板与验收清单 |
| [scripts/README.md](scripts/README.md) / `examples/` | 可运行工具、限制与 adapter 契约 |
# 基线与测量协议

## 1. 保存现场

以下是模板，先确认项目路径、依赖和设备，再替换变量；不要盲目占满 GPU。

~~~bash
cd /path/to/repo
RUN=$(mktemp -d /tmp/gemm-opt.XXXXXX)
export RUN
git status --short | tee "$RUN/status.txt"
git rev-parse HEAD > "$RUN/commit.txt"
git diff --binary > "$RUN/working-tree.patch"
# git diff 不含 untracked 文件，必须按实际依赖另外复制。
cp kernels/scaled_gemm_gfx950.py "$RUN/baseline.py"
cp kernels/gemm_a16w16_gfx950_utils.py "$RUN/baseline_utils.py"
sha256sum "$RUN"/baseline*.py > "$RUN/source.sha256"
date -Is > "$RUN/time.txt"
rocm-smi --showuse --showclocks --showpids > "$RUN/gpu.txt" 2>&1
python - <<'PY' > "$RUN/python-env.txt"
import sys, torch, flydsl
print(sys.version)
print("torch", torch.__version__, "HIP", torch.version.hip)
print("flydsl", flydsl.__file__)
if torch.cuda.is_available():
    print(torch.cuda.get_device_properties(0))
PY
~~~

再保存 `hipcc --version`、`rocprofv3 --version`、FlyDSL/compiler 构建 SHA。
选项不兼容先查 `--help`，记录失败，不编造结果。visible index 与 profiler
agent/device index 可能不同，必须映射到同一物理 GPU。

**baseline 隔离**：
- 只改 kernel 且依赖不变：可以用不同 module name 加载两份源文件。
- 改 shared utils/compiler：两份 module 可能仍共用 candidate 依赖；
  需要完整快照/独立 worktree、cache、环境，按 ABBA 顺序重复子进程测量。
- 不修改全局安装包、不清空用户的 JIT cache。
- 不与编译压力/正确性/其他 GPU 作业并行跑基准。
- clock 锁定需授权、记录和恢复；没锁 clock 就如实说明。

## 2. 分清测量目标

| 测法 | 包含 | 适合回答 |
|---|---|---|
| GPU profiler kernel duration | 单次 device dispatch | 哪个 kernel 慢 |
| HIP Graph + events | graph replay/device execution | 稳定 device-side A/B |
| Python launch loop + events | GPU elapsed，可能混入提交空洞 | 当前提交模式的实际延迟 |
| CPU wall-clock + synchronize | host + device + synchronization | API 端到端延迟 |
| 首次调用 | JIT/alloc/warmup 等 | 冷启动，单独报告 |

events 必须放在正确 stream 并等待完成。Graph 结果不代表 host 延迟；
profiler 插桩耗时不用于最终 speedup。

## 3. 推荐 A/B 流程

1. 同 GPU/输入/shape/layout/stride/dtype/policy/输出地址复用方式。
2. 预分配、编译、实际 launch 两个版本；固定随机种子。
   本项目首次 `run_cached` 编译可能执行 kernel，不是纯编译。
3. 计时外验证独立 oracle；两份输出相等本身不保证它们都正确。
4. warmup 所有 slot；split-K buffer 初始化、非连续输入物化方式要一致。
5. capture 内不引入首次 JIT/非法分配，所有 captured tensor 保持存活。
6. 8 次 warmup replay 是起点，不是固定标准；确认 clock/温度稳定。
7. 每样本 64–256 launch，15–25 轮，至少再独立运行一次。
8. 两版本 AB/BA 交替。N 版本轮转+镜像。
   **陷阱**：用 `r % N` 轮转同时 `r % 2` 翻转，N=2 时可能永远 AB！
   附带脚本用 `(r // 2) % N` 轮转、奇数轮翻转。
9. 保存 raw samples；报告 median、p10/p90、MAD，查看 paired latency ratio。
   不静默丢弃离群点；记录它是否与 profiler/clock/并发对应。
10. 噪声容忍度先约定。小于离散度且跨轮不一致的差别按持平处理。

## 4. Hot / rotary / cold

Rotary 不保证 cold cache。明确 working-set bytes、slots、allocation、
输入输出复用和 split-K read-modify-write 对 cache 的影响。

NT FP8 + BF16 每 slot 粗算：
~~~text
M*K + N*K + 2*M*N + 4*(M+N) bytes
~~~
再加 bias、工作区等。8192³ 的 15 slots 接近 4 GiB。
名为 “8 GiB target” 的变量不表示 resident footprint 为 8 GiB：读 slot 公式。
小 shape 限制 slots，否则 host/capture 元数据过大。

## 5. 可运行 adapter 模板

从 skill 目录执行：
~~~bash
HIP_VISIBLE_DEVICES=0 FLYDSL_RUNTIME_CACHE_DIR="$RUN/cache-ab" \
python scripts/benchmark_ab.py \
  --adapter examples/scaled_gemm_adapter.py \
  --baseline "$RUN/baseline.py" \
  --candidate /path/to/repo/kernels/scaled_gemm_gfx950.py \
  --shape 8192 8192 8192 --slots 15 --rounds 25 --launches 128 \
  --mode graph --output "$RUN/ab.json"
~~~

模板 adapter 仅覆盖 scaled GEMM **NT/HTI/BF16/no-bias**。其他路径应新增 adapter，
同时更改 oracle。shared dependency 改动不能靠同进程模板证明非回归。
先 small-shape smoke；不要在无容量检查时申请大量 rotary buffers。

## 6. 回归矩阵

| 类别 | 至少包含 |
|---|---|
| 目标 | 用户 shape，原 policy |
| 小工作量 | 小 M/N、最小合法 K |
| 循环边界 | drain-only、remainder、bulk+remainder、stage wrap |
| 形状 | square、rectangular、partial M/N |
| 模式 | patch 影响的 layouts/MMA/stages/split/slice |
| API | Graph + 实际调用模式；涉及 host 时测 wall-clock |

`latency_change_pct = (candidate / baseline - 1) * 100`，负值更快。
它不等于 throughput speedup，不混用两个百分比。
# Trace / PMC / PC sampling SOP

## 1. 先问 timeline 还是 kernel 内部

**timeline 症状**：
- 同一个 GEMM 用户 API 多发 kernel、memcpy 或 host synchronize。
- launch 间出现 CPU gap；Graph 下快但 eager 慢。
- 输出 alloc、`.contiguous()`、编译、scale reshape 或 sync buffer 初始化混入计时。
- 多 stream 意外串行、default-stream dependency、Graph 捕获了错误 stream。

**kernel 内部症状**：
- 同 dispatch 资源/输入条件下 device duration 仍不同。
- 问题随 K 稳定增长；怀疑 LDS/VALU/内存/计算/等待。
- occupancy cliff、bank conflict、atomic contention、pipeline drain。

先最轻量 kernel/API trace，再针对性加 PMC；不要一次采所有 counter。

## 2. 查询工具能力

~~~bash
rocprofv3 --version
rocprofv3 --help
rocprofv3-avail --help
rocprofv3-avail list --agent
rocprofv3-avail -d 0 list --pmc
rocprofv3-avail -d 0 info --pmc SQ_LDS_BANK_CONFLICT SQ_WAIT_INST_LDS SQ_INSTS_MFMA
rocprofv3-avail pmc-check --help
~~~

`-d 0` 是查询工具的 device，不保证等于 `HIP_VISIBLE_DEVICES=0` 映射。
确认 gcnArchName、PCI/UUID、agent ID，记录 exact commands。
换版本时字段、counter/derived metric 和同时可采数量都会变化。

## 3. Timeline trace

~~~bash
HIP_VISIBLE_DEVICES=0 rocprofv3 \
  --kernel-trace --hip-trace --memory-copy-trace --marker-trace \
  --output-format csv --output-directory "$RUN/trace-baseline" \
  -- python trace_probe.py --variant baseline
~~~

`trace_probe.py` 要含明确 warmup 与稳定重复区间。可以 ROCTx 标记 shape/variant；
不要靠进程启动后第 N 秒猜 warmup 结束。

分析：
1. 定位实际 kernel symbol，确认不是不同算法/policy。
2. 将 API enqueue、kernel start/end、memcpy、sync 配对到 correlation/queue。
3. 同 stream 计算 dispatch 间空洞；跨 stream 不可机械相加 GPU duration。
4. 分开 warmup、first JIT、steady-state、Graph capture/replay。
5. 是否频繁 runtime alloc / contiguous copy？是否 benchmark 自身逐次 synchronize？
6. 对照无 profiler baseline，量化 observer effect。

CSV 适合统计；可用工具支持的 pftrace/Perfetto 查看 timeline，
先查该版本输出格式。保存原 trace，不能只留截图。

## 4. 小批 PMC

当时 gfx950 环境验证过的 counter 集合：
~~~bash
HIP_VISIBLE_DEVICES=0 rocprofv3 \
  --pmc SQ_LDS_BANK_CONFLICT SQ_INSTS_MFMA SQ_WAIT_INST_LDS \
        SQ_WAIT_ANY SQ_INSTS_VALU SQ_INSTS_SALU \
  --kernel-include-regex 'hgemm_fp8' \
  --kernel-iteration-range 3-6 \
  --output-format csv --output-directory "$RUN/pmc-baseline" \
  -- python counter_probe.py --variant baseline
~~~

这是示例，不是对未来工具版本的保证。先检查同时采集能力；
不能同时采的集合拆 pass，并确认各 pass workload 相同。
iteration-range 的包含语义先看工具说明/输出，不假定“第3次一定 warm”。

counter probe：
- 一个已固定编译的 specialization，重复调用+同步；
- 不运行整个 pytest/autotuner；
- 只采目标 kernel；过滤后核验 dispatch 数、shape、grid、VGPR、LDS；
- hot/rotary 模式与比较方相同，PMC probe 模式与正式基准不同则注明。

## 5. 选择与解释指标

| 假设 | 看什么 | 不能推出什么 |
|---|---|---|
| LDS bank conflict | `SQ_LDS_BANK_CONFLICT`，`SQ_WAIT_INST_LDS`，lane 地址 | counter 高不等于全部 wall time 都浪费在 LDS |
| 工作量变化 | `SQ_INSTS_MFMA`、VALU/SALU/VMEM/LDS | ISA 静态数不能直接替代动态 count |
| pipeline issue | WAIT/LDS issue、MFMA utilization/coexec | 不同 wave 的等待不可加成 kernel latency |
| global memory | bytes/request、cache hit/miss、DRAM busy | cold hot 模式不同会完全改变结论 |
| occupancy | active waves、resources、grid distribution | VGPR +2 不一定跨档 |
| split-K 原子争用 | atomic requests、memory wait、分区数 | 加 split 并非必然提升并行效率 |

逐个阅读 Description、Block、Dimensions 和单位：
- per-SE/per-XCC/per-SIMD；工具是否已聚合。
- cycles/quad-cycles/wave-cycles/requests，不能混加。
- derived counter 可能是 ratio/average，不能对 dimension 无脑求和。
- profiling metadata register 编码可能不同于 ISA `.vgpr_count`。

`counter_summary.py` 默认要求**每 dispatch 每 counter 一行**；
遇到多 dimension 行会报错，只有确认 raw count 可加和时才传 `--sum-dimensions`。
它按 kernel/agent/grid/block 分组，不把不同配置混成平均数。

~~~bash
python scripts/counter_summary.py "$RUN"/pmc-baseline/**/*counter_collection.csv \
  --output "$RUN/pmc-summary.json"
~~~
shell 的 `**` 需启用 globstar，或用 `find` 得到具体路径。

比较每 dispatch 的 raw count + mean/median，必要时归一化：
`count / waves`、`count / MFMA`、`count / K_tiles`。分母和单位必须写清。

## 6. PC sampling / thread trace

只有 timeline+PMC 还定位不清时升级：
1. `rocprofv3-avail list --pc-sampling` / `info --pc-sampling` 查询支持。
2. 查 sampling method、interval、unit、beta/support 要求，不能照抄别的 arch。
3. 保存 code object 与 symbol/source map，将 hot PCs 映射到 LDS wait、
   MFMA dependency、branch、scratch/atomic。
4. 高 sample 数是热点相关证据，不自动等于该指令 latency：
   sampling 偏置、采样方法、等待归因规则都要核验。
5. 若用 thread trace/SQTT，先查 ROCm 版本支持、权限和开销；
   只采少量目标 dispatch，避免巨大文件/运行时扰动。
6. 用单变量 patch + 无 profiler benchmark 再证实，而不是以热图收尾。

## 7. 一条合格的根因结论

> 两者动态 MFMA 数一致、LDS/occupancy 未变；baseline 的 bank-conflict
> 比 candidate 高。地址推导发现 lane value K 位与 swizzle 冲突。
> 仅改 K permutation 后冲突数下降、LDS issue wait 下降，正确性保持，
> 无 profiler A/B 重复改善。因此确认该 mapping 是主要原因之一。
> 剩余差距另由指令 encoding/调度/尾部解释，未归因部分明确保留。

**不是**：“看起来像 LDS 问题，所以我改了所有 barrier 后变快了。”
# ASM / IR 深入分析 SOP

## A. 获取实际生成代码

**先查 dispatch**：打印/记录被选 symbol、constexpr config、grid、block、dynamic
shape/stride 和 cache key。只看 Python 函数名可能分析了错误 specialization。

FlyDSL 示例（先用小合法 shape 触发同一 specialization）：
~~~bash
# compile_probe.py 是你为当前 policy 写的单次调用程序，不含 autotuner。
HIP_VISIBLE_DEVICES=0 \
FLYDSL_RUNTIME_CACHE_DIR="$RUN/cache-baseline" \
FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$RUN/ir-baseline" \
python compile_probe.py --variant baseline > "$RUN/compile-baseline.log" 2>&1

HIP_VISIBLE_DEVICES=0 \
FLYDSL_RUNTIME_CACHE_DIR="$RUN/cache-candidate" \
FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$RUN/ir-candidate" \
python compile_probe.py --variant candidate > "$RUN/compile-candidate.log" 2>&1

find "$RUN"/ir-* -name '*.s' -print
~~~

上述环境变量在本仓库实战使用过，换 FlyDSL 版本仍要检查是否存在。
**相同 symbol 的多个 variant 不能共用 dump 目录**，后一次可能覆盖前一次。
pipeline 数字编号不是稳定 API，按 pass 名找文件。

没有 ISA dump 时，用当前 ROCm `llvm-objdump --help` 确认反汇编方式，
对保存的 code object 做 `llvm-objdump -d`；记录目标 arch。
不要对不可运行的 dump 宣称“实测生成结果”。

## B. 逐层检查 IR

1. origin：Tensor shape/stride、tiled_mma、copy atom、permutation。
2. canonicalize/layout lowering：哪些 shape/stride 已 constexpr？
   K uniform offset 是否进入 per-lane 地址？swizzle 作用在哪些 bits？
3. atom-call-to-SSA / regmem-to-vector-SSA：
   `fx.gemm` 的 register memory 是否完全提升？实际残留 load/store 是否 scratch？
4. ROCDL/LLVM：目标 intrinsic、scale 常量、format、op_sel、向量宽度，
   loop-carried values、pointer address space、alias/volatile/atomic。
5. ISA：最终指令和寄存器分配才是证据，IR 中的 rmem 名字不等于实际 spill。

### 代码风格与 SSA

`consume(c00, a0, b0, True)` 可通过原地更新 Python fragment list 实现，
元素仍为 SSA Vector；不必为了无等号变成 GPU store。

但编译器的 AST loop-state 分析未必看见函数内副作用。动态 loop 边界可能仍需：
~~~python
c00, c01, c10, c11 = compute_k_pair(k_tile, c00, c01, c10, c11)
~~~
以编译器实现、IR iter_args、跨多次迭代的正确性为准。不为风格删必要返回值。

## C. ISA 六步检查

### 1. Kernel metadata / occupancy

记录 VGPR、SGPR、AGPR（若有）、LDS、scratch、spill、wave size、workgroup size。
- ISA metadata 与 profiler 的 register 数可能采用不同编码/分配单位。
- 246→248 个 VGPR 不自动代表 occupancy 下降；检查分配粒度/阈值和 LDS 限制。
- static spill=0 不能单独证明 memory 路径无问题。
- ABI 删参可能改变 SGPR、指令调度；不能先承诺 ISA 不变。

### 2. 划分控制流区域

标注 prologue / steady-state loop / remainder / drain / epilogue。
回边地址、小块名字和真实 induction/update 都要读；脚本只识别候选回边。

~~~bash
python scripts/asm_summary.py "$RUN"/ir-baseline/*/*.s \
  --output "$RUN/baseline-asm.json"
python scripts/asm_summary.py "$RUN"/ir-candidate/*/*.s \
  --output "$RUN/candidate-asm.json"
diff -u "$RUN/baseline-asm.json" "$RUN/candidate-asm.json"
~~~

不要把全文件计数直接比较：4-K unroll 的静态 MFMA 是 2-K unroll 的两倍。
填写：
~~~text
loop A: 128 MFMA / 4 K tiles = 32 MFMA per tile
loop B:  64 MFMA / 2 K tiles = 32 MFMA per tile
dynamic total = sum(region executions * instructions per region)
~~~
也检查 remainder 是否实际上执行，partial/早退出时次数是否变化。

### 3. 指令类别与数据路径

- MFMA shape、`mfma_scale` vs `mfma`、format 与 scale/op_sel。
- `ds_read_b128` / transposed LDS read，`ds_write_b16`，向量/标量访问。
- async buffer load LDS 数量、`m0` 设置、`soffset` vs `voffset`。
- address VALU/SALU、额外 `v_mov`、convert/shuffle/permute。
- scratch load/store、atomic、global store 向量宽度。
- 数量相等仍可能有不同 bank conflict、依赖和 issue 顺序。

### 4. Lane 地址与 LDS bank

建立表而不是只读 layout 字符串：
~~~text
lane | wave/group | A/B row | logical K | vector bytes |
swizzled byte offset | bank words touched | hardware service subgroup
~~~

步骤：
1. 展开 MMA TV layout：thread bits 和 value bits 分别落在 M/N/K 哪些维度。
2. 展开 tiled-copy/retile：每条 LDS 指令实际读取的 lane 起始地址/宽度。
3. 展开 LDS physical layout 和 XOR；G2S 写地址必须与 S2R 读地址一致。
4. 以**目标架构** bank 宽度/数量、read 指令 service subgroup、广播规则计算冲突。
   bank-index 的起点通常形如 `(byte_offset / bank_word_bytes) % bank_count`，
   但跨整 wave 简单计数会忽略服务分组/广播，不能代替 ISA 文档或 PMC。
5. 验证 vec alignment 和 swizzle dest bits 是否越出 contiguous extent。
6. 修改 permutation 必须对 A/B、logical coordinate 和 MMA ABI 保持一致。

历史关键案例：16x16x128，K permutation 从
`(16,4,2):(1,16,64)` 改成 `(16,2,4):(1,64,16)`，
从每 lane 连续 K+0/K+16 变为 K+0/K+64，在当时 `Swizzle<3,4,4>`
和 `ds_read_b128` 下消除了主体冲突。**不是所有 block_k/MMA/layout 都适用**。

### 5. 关键路径和同步

画每个 wave 的：
~~~text
LDS load -> lgkm wait -> MFMA consumer
DMA issue -> vmcnt completion -> CTA communication -> LDS read
last AB read -> storage reuse as C -> ds write -> barrier -> global store
~~~

区分：
- `rocdl.sched_barrier(0)`：约束 compiler scheduling，不是跨线程同步。
- `s_barrier`：硬件同步与 wave phase，不能当作任意 memory-fence 替代物。
- `gpu.barrier`：DSL/IR memory effects 可能引入额外 fence/wait，检查实际 lowering。
- `s_waitcnt(vmcnt=...)`：等待计数器，不负责其他 wave 都抵达。
- 不同架构 load/store/LDS counter 语义不同；从 gfx950 迁到其他 arch 必须重查。

对手工 vmcnt：
~~~text
位置 | 自上个 wait 后各 batch issue 数 | 总未完成数 |
保留哪几批 outstanding | 即将读取哪片 LDS | buffer 可覆写时刻
~~~
改 load 数、batch fence、scale/bias memory placement 后全部重算。

对 HTI 错相 barrier：
~~~text
阶段 | M-wave group 0 已遇 barrier 数 | group 1 已遇数 |
该 phase 交换的地址集合 | 谁读/谁写
~~~
“表面 barrier 多余”不是删它的理由。全局 C-shuffle 可能跨 M groups，
另一个参考实现的 wave-local shuffle 则不需要相同 phase balancing。

### 6. 验证改动是否必要

- 对等重构优先 bytewise ISA/hash（含 metadata），再测试。
- 若只是 symbol/调试位置变化，可以另比较 stripped instruction stream，
  但同时保留原文件与 resources/ABI，不能用“归一化相同”替代完整证明。
- 用 microbenchmark/PMC 证实推断。VGPR/指令数下降但耗时不变应如实报告。
- 单改 `traversal_order`、K permutation、scale 状态优于全套重写；
  收益有限时不要声称它解释了全部差距。
/home/yuxu/flydsl-examples/.git/HEAD
/home/yuxu/flydsl-examples/.git/config
/home/yuxu/flydsl-examples/.git/description
/home/yuxu/flydsl-examples/.git/hooks/applypatch-msg.sample
/home/yuxu/flydsl-examples/.git/hooks/commit-msg.sample
/home/yuxu/flydsl-examples/.git/hooks/fsmonitor-watchman.sample
/home/yuxu/flydsl-examples/.git/hooks/post-update.sample
/home/yuxu/flydsl-examples/.git/hooks/pre-applypatch.sample
/home/yuxu/flydsl-examples/.git/hooks/pre-commit.sample
/home/yuxu/flydsl-examples/.git/hooks/pre-merge-commit.sample
/home/yuxu/flydsl-examples/.git/hooks/pre-push.sample
/home/yuxu/flydsl-examples/.git/hooks/pre-rebase.sample
/home/yuxu/flydsl-examples/.git/hooks/pre-receive.sample
/home/yuxu/flydsl-examples/.git/hooks/prepare-commit-msg.sample
/home/yuxu/flydsl-examples/.git/hooks/push-to-checkout.sample
/home/yuxu/flydsl-examples/.git/hooks/sendemail-validate.sample
/home/yuxu/flydsl-examples/.git/hooks/update.sample
/home/yuxu/flydsl-examples/.git/index
/home/yuxu/flydsl-examples/.git/info/exclude
/home/yuxu/flydsl-examples/.git/logs/HEAD
/home/yuxu/flydsl-examples/.git/packed-refs
/home/yuxu/flydsl-examples/.gitignore
/home/yuxu/flydsl-examples/.pytest_cache/.gitignore
/home/yuxu/flydsl-examples/.pytest_cache/CACHEDIR.TAG
/home/yuxu/flydsl-examples/.pytest_cache/README.md
/home/yuxu/flydsl-examples/README.md
/home/yuxu/flydsl-examples/__pycache__/test_gemm_a16w16_gfx950.cpython-312-pytest-9.0.3.pyc
/home/yuxu/flydsl-examples/__pycache__/test_scaled_gemm_gfx950.cpython-312-pytest-9.0.3.pyc
/home/yuxu/flydsl-examples/__pycache__/test_scaled_gemm_gfx950.cpython-312.pyc
/home/yuxu/flydsl-examples/gemm_a16w16_tuned.jsonl
/home/yuxu/flydsl-examples/gemm_tune.py
/home/yuxu/flydsl-examples/images/gemm_a16w16_benchmark.svg
/home/yuxu/flydsl-examples/images/gemm_a16w16_ft_benchmark_3way.svg
/home/yuxu/flydsl-examples/kernels/__init__.py
/home/yuxu/flydsl-examples/kernels/__pycache__/__init__.cpython-312.pyc
/home/yuxu/flydsl-examples/kernels/__pycache__/common.cpython-312.pyc
/home/yuxu/flydsl-examples/kernels/__pycache__/gemm_a16w16_gfx950.cpython-312.pyc
/home/yuxu/flydsl-examples/kernels/__pycache__/gemm_a16w16_gfx950_utils.cpython-312.pyc
/home/yuxu/flydsl-examples/kernels/__pycache__/scaled_gemm_gfx950.cpython-312.pyc
/home/yuxu/flydsl-examples/kernels/common.py
/home/yuxu/flydsl-examples/kernels/gemm_a16w16_gfx950.py
/home/yuxu/flydsl-examples/kernels/gemm_a16w16_gfx950_utils.py
/home/yuxu/flydsl-examples/kernels/scaled_gemm_gfx950.py
/home/yuxu/flydsl-examples/temp/gemm_a16w16_tuned.jsonl
/home/yuxu/flydsl-examples/test_gemm_a16w16_gfx950.py
/home/yuxu/flydsl-examples/test_scaled_gemm_gfx950.py
/home/yuxu/flydsl-examples/torch_benchmark.py
/home/yuxu/flydsl-examples/update_aiter_configs.py
/home/yuxu/flydsl-examples/__pycache__/test_scaled_gemm_gfx950.cpython-312-pytest-9.0.3.pyc
/home/yuxu/flydsl-examples/__pycache__/test_scaled_gemm_gfx950.cpython-312.pyc
/home/yuxu/flydsl-examples/kernels/__pycache__/scaled_gemm_gfx950.cpython-312.pyc
/home/yuxu/flydsl-examples/kernels/scaled_gemm_gfx950.py
/home/yuxu/flydsl-examples/test_scaled_gemm_gfx950.py
/home/yuxu/aiter/aiter/configs/model_configs/glm5_mxfp8_tuned_fmoe.csv
/home/yuxu/aiter/aiter/configs/model_configs/glm5_mxfp8_untuned_fmoe.csv
/home/yuxu/aiter/aiter/configs/model_configs/minimax_m3_mxfp8_tuned_fmoe.csv
/home/yuxu/aiter/aiter/configs/model_configs/minimax_m3_mxfp8_untuned_fmoe.csv
/home/yuxu/aiter/aiter/ops/flydsl/__pycache__/mxfp8_128_bpreshuffle_gemm_gfx1250.cpython-312.pyc
/home/yuxu/aiter/aiter/ops/flydsl/gemm_tune/flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common.py
/home/yuxu/aiter/aiter/ops/flydsl/mxfp8_128_bpreshuffle_gemm_gfx1250.py
/home/yuxu/aiter/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_mxfp8.py
/home/yuxu/aiter/aiter/ops/triton/_triton_kernels/quant/__pycache__/fused_mxfp8_quant.cpython-312.pyc
/home/yuxu/aiter/aiter/ops/triton/_triton_kernels/quant/fused_mxfp8_quant.py
/home/yuxu/aiter/aiter/ops/triton/quant/__pycache__/fused_mxfp8_quant.cpython-312.pyc
/home/yuxu/aiter/aiter/ops/triton/quant/fused_mxfp8_quant.py
/home/yuxu/aiter/csrc/py_itfs_cu/asm_fmha_fwd_mxfp8.cu
/home/yuxu/aiter/csrc/py_itfs_cu/asm_mxfp8fp4gemm.cu
/home/yuxu/aiter/hsa/gfx1250/fmha_fwd_mxfp8
/home/yuxu/aiter/hsa/gfx1250/fmha_fwd_mxfp8/fmha_fwd_mxfp8.csv
/home/yuxu/aiter/hsa/gfx1250/fmha_fwd_mxfp8/fmha_fwd_mxfp8_d128.co
/home/yuxu/aiter/hsa/gfx1250/fmha_fwd_mxfp8/fmha_fwd_mxfp8_d128_causal.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp4_ABpreShuffle_256x256_4x4_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp4_ABpreShuffle_64x512_4x1_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp4_BpreShuffle_256x256_4x4_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp4_BpreShuffle_64x512_4x1_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x4_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp8_ABpreShuffle_64x512_4x1_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp8_BpreShuffle_256x256_4x4_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/f8gemm_bf16_mxfp8fp8_BpreShuffle_64x512_4x1_ps.co
/home/yuxu/aiter/hsa/gfx1250/mxfp8fp4gemm/mxfp8fp4gemm.csv
/home/yuxu/aiter/hsa/gfx950/fmha_v4_fwd/fwd_hd128_mxfp8.co
/home/yuxu/aiter/hsa/gfx950/fmha_v4_fwd/fwd_hd128_mxfp8_sparse.co
/home/yuxu/aiter/op_tests/test_fmha_fwd_mxfp8_asm.py
/home/yuxu/aiter/op_tests/test_moe_mxfp8_passthrough.py
/home/yuxu/aiter/op_tests/test_mxfp8fp4gemm.py
/home/yuxu/aiter/op_tests/triton_tests/quant/test_quant_mxfp8.py
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# ===============================================================================
# gfx1250 F8GEMM ASM Support Matrix
# -------------------------------------------------------------------------------
#  OUTTYPE | A_PRESHUFFLE | B_PRESHUFFLE | B_INTYPE |   M    |   N    |   K
# ---------+--------------+----------+--------+--------+------------------------
#  BF16    |      0       |      1       |  MXFP8   | %1==0  | %16==0 | %128==0
#  BF16    |      0       |      1       |  MXFP4   | %1==0  | %16==0 | %128==0
#  BF16    |      1       |      1       |  MXFP8   | %2==0  | %16==0 | %128==0
#  BF16    |      1       |      1       |  MXFP4   | %2==0  | %16==0 | %128==0
# -------------------------------------------------------------------------------
# Notes:
#  - B_PRESHUFFLE is always 1 (B is always pre-shuffled).
#  - A_PRESHUFFLE=1 tightens the M constraint from %1==0 to %2==0.
#  - K is always a multiple of 128.
#  - OUTTYPE is BF16-only today. fp8 out (e4m3 + per-block E8M0, as f4gemm does)
#    is planned; the sweep axis and dispatch seam below are already in place.
# ===============================================================================

import argparse
import itertools
import sys

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.shuffle import (
    shuffle_mxfp8fp4_a,
    shuffle_mxfp8fp4_b,
    shuffle_mxfp8fp4_scale,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils

try:
    import bench_init
except ImportError as e:
    if e.name != "bench_init":
        raise
    from op_tests import bench_init

torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 1000)

SUPPORTED_GFX = ["gfx1250"]

_OUT_DTYPE = {"bf16": dtypes.bf16}

# gfx1250 F8GEMM .co is a persistent shader: it always launches PERSISTENT_TG
# threadgroups regardless of problem size (must match the .co's WG_MAX).
PERSISTENT_TG = 256


def _heuristic_tile(M):
    """Tile (tile_m, tile_n) the cpp dispatch picks for this M (mirrors
    get_heuristic_kernel in asm_mxfp8fp4gemm.cu): M<=64 wastes most of a 256-tall
    tile's rows, so it takes the 64x512 variant; any larger M takes 256x256."""
    return (64, 512) if M <= 64 else (256, 256)


def _report_active_tg(M, N, tile_m, tile_n, label):
    """Warn when the persistent shader's TG slots aren't fully packed.

    The .co always launches PERSISTENT_TG (256) threadgroups. The real work is
    ceil(M/tile_m) * ceil(N/tile_n) tiles; when that isn't a multiple of 256 the
    final wave leaves the leftover TG slots idle (wasted CUs) -> "poor perf".
    (Moved here from the cpp dispatch so the report lives with the test.)
    """
    tg_m = (M + tile_m - 1) // tile_m
    tg_n = (N + tile_n - 1) // tile_n
    active_tg = tg_m * tg_n
    wave_active = (
        PERSISTENT_TG if active_tg % PERSISTENT_TG == 0 else active_tg % PERSISTENT_TG
    )
    info = (
        f"{label}: active {wave_active}/{PERSISTENT_TG} TG "
        f"({tg_m} M-tiles x {tg_n} N-tiles, tile_m={tile_m}, tile_n={tile_n})"
    )
    if active_tg % PERSISTENT_TG == 0:
        aiter.logger.info("dispatch to %s", info)
    else:
        tag = "\033[31mpoor perf\033[0m" if sys.stderr.isatty() else "poor perf"
        aiter.logger.warning("dispatch to %s - %s!", info, tag)


PERF_SHAPES = {
    "a8w8": [
        (32768, 16384, 8192),  # compute-bound
        (2, 1048576, 16384),  # memory-bound (N16K x BS64 folded into M)
    ],
    "a8w4": [
        (16384, 16384, 16384),  # compute-bound
        (2, 1048576, 16384),  # memory-bound
    ],
}
FUNC_SHAPES = [
    # qkv_proj
    (1, 1280, 8192),
    (32, 1280, 8192),
    (64, 1280, 8192),
    (128, 1280, 8192),
    (192, 1280, 8192),
    (256, 1280, 8192),
    (320, 1280, 8192),
    (512, 1280, 8192),
    (1024, 1280, 8192),
    (2048, 1280, 8192),
    (4096, 1280, 8192),
    (8192, 1280, 8192),
    (16384, 1280, 8192),
    # attn_out
    (1, 8192, 1024),
    (32, 8192, 1024),
    (64, 8192, 1024),
    (128, 8192, 1024),
    (192, 8192, 1024),
    (256, 8192, 1024),
    (320, 8192, 1024),
    (512, 8192, 1024),
    (1024, 8192, 1024),
    (2048, 8192, 1024),
    (4096, 8192, 1024),
    (8192, 8192, 1024),
    (16384, 8192, 1024),
    # hipmm gelu_bias
    (32, 3072, 768),
    (4096, 3072, 768),
    (8192, 3072, 768),
    # hipmm preshuffle
    (16, 7424, 8192),
    (32, 7424, 8192),
    (48, 7424, 8192),
    (64, 7424, 8192),
    (4096, 7424, 8192),
    (5120, 7424, 8192),
    (8192, 7424, 8192),
    # partial_tile.
    (128, 384, 8192),
    (66, 384, 8192),
    (65, 384, 8192),
]

MX_SCALE_BLOCK = 32

# checkAllclose returns 0 when all-close, else the mismatch fraction. Its own
# verdict thresholds: pass (0) / warning (<= tol_err_ratio) / failed (above).
_TOL_ERR_RATIO = 0.05  # matches checkAllclose default tol_err_ratio


def _verdict(err):
    if err == 0:
        return "pass"
    return "warning" if err <= _TOL_ERR_RATIO else "failed"


def _support_reason(outtype, apre, M, N, K):
    """Support matrix gate. Returns None if the (outtype,apre,M,N,K) combo
    is supported, else a short reason string (row marked "not support"). Mirrors
    the dispatch heuristic in asm_mxfp8fp4gemm.cu so shapes are skipped before the
    shuffle/prep step rather than crashing on an assert."""
    if outtype not in _OUT_DTYPE:
        return f"outtype {outtype}"  # no kernel for this output format yet
    if K % 128 != 0:
        return "K%128"  # A (m/2,k/128) preshuffle
    if N % 16 != 0:
        return "N%16"  # B 16x16 preshuffle
    if apre and M % 2 != 0:
        return "apre M%2"  # A (m/2,k/128) preshuffle
    return None


def _ref(intype, A, B, sA, sB, M, N):
    # Reference only: fp32 math, cast back. Not timed, not in the table.
    A_f32 = A.to(torch.float32)[:M]
    if intype == "a8w4":
        B_f32 = fp4_utils.mxfp4_to_f32(B)[:N]
    else:
        B_f32 = B.to(torch.float32)[:N]
    sA_f = fp4_utils.e8m0_to_f32(sA).repeat_interleave(MX_SCALE_BLOCK, dim=1)
    sB_f = fp4_utils.e8m0_to_f32(sB).repeat_interleave(MX_SCALE_BLOCK, dim=1)
    return (A_f32 * sA_f) @ (B_f32 * sB_f).T


def _const_mxfp8(rows: int, k: int, val: float) -> torch.Tensor:
    # Constant mxfp8 (e4m3): a single representable value, deterministic for perf.
    return torch.full((rows, k), val, dtype=torch.float32).to(torch.float8_e4m3fn)


def _prep(
    intype: str, M: int, N: int, K: int, apre: int, data_init: str, scale_init: str, gen
):
    """Build raw + shuffled device tensors and the f32 golden reference.

Summary options:
  --summary-output-file SUMMARY_OUTPUT_FILE
                                        Output summary to a file, stdout, or stderr (default: stderr)
  -u {sec,msec,usec,nsec}, --summary-units {sec,msec,usec,nsec}
                                        Timing units for output summary

Kernel naming options:
  -M [BOOL], --mangled-kernels [BOOL]   Do not demangle the kernel names
  -T [BOOL], --truncate-kernels [BOOL]  Truncate the demangled kernel names. In earlier rocprof versions, this was known as --basenames [on/off]
  --kernel-rename [BOOL]                Use region names defined by roctxRangePush/roctxRangePop regions to rename the kernels. Known as --roctx-rename in earlier rocprof versions

Filtering options:
  --kernel-include-regex REGULAR_EXPRESSION
                                        Include the kernels matching this filter from counter-collection and thread-trace data (non-matching kernels will be excluded)
  --kernel-exclude-regex REGULAR_EXPRESSION
                                        Exclude the kernels matching this filter from counter-collection and thread-trace data (applied after --kernel-include-regex option)
  --kernel-iteration-range KERNEL_ITERATION_RANGE [KERNEL_ITERATION_RANGE ...]
                                        Iteration range
  -P (START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) [(START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) ...], --collection-period (START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) [(START_DELAY_TIME):(COLLECTION_TIME):(REPEAT) ...]
                                        The times are specified in seconds by default, but the unit can be changed using the `--collection-period-unit` option. Start Delay Time is the time in seconds before the collection begins, Collection Time is the duration in seconds for which data is collected, and Rate is the number of times the cycle is repeated. A repeat of 0 indicates that the cycle will repeat indefinitely. Users can specify multiple configurations, each defined by a triplet in the format `start_delay:collection_time:repeat`
  --collection-period-unit {hour,min,sec,msec,usec,nsec}
                                        To change the unit used in `--collection-period` or `-P`, you can specify the desired unit using the `--collection-period-unit` option. The available units are `hour` for hours, `min` for minutes, `sec` for seconds, `msec` for milliseconds, `usec` for microseconds, and `nsec` for nanoseconds
  --selected-regions [BOOL]             If set, rocprofv3 will only profile regions of code surrounded by roctxProfilerResume(0) and roctxProfilerPause(0)

Perfetto-specific options:
  --perfetto-backend {inprocess,system}
                                        Perfetto data collection backend. 'system' mode requires starting traced and perfetto daemons
  --perfetto-buffer-size KB             Size of buffer for perfetto output in KB. default: 1 GB
  --perfetto-buffer-fill-policy {discard,ring_buffer}
                                        Policy for handling new records when perfetto has reached the buffer limit
  --perfetto-shmem-size-hint KB         Perfetto shared memory size hint in KB. default: 64 KB

Display options:
  -L [BOOL], --list-avail [BOOL]        List available PC sampling configurations and metrics for counter collection. Backed by a valid YAML file. In earlier rocprof versions, this was known as --list-basic, --list-derived and --list-counters
  --group-by-queue [BOOL]               For displaying the HIP streams that kernels and memory copy operations are submitted to rather than HSA queues.

Advanced options:
  --preload [PRELOAD ...]               Libraries to prepend to LD_PRELOAD (useful for sanitizer libraries)
  --rocm-root PATH                      Use the given path as the root ROCm path instead of the relative path of this script
  --sdk-soversion SDK_SOVERSION         Use provided rocprofiler-sdk shared object version number when resolving library paths, e.g. `--sdk-soversion=X` for librocprofiler-sdk.so.X
  --sdk-version SDK_VERSION             Use provided rocprofiler-sdk version number when resolving library paths, e.g. `--sdk-version=X.Y.Z` for librocprofiler-sdk.so.X.Y.Z
  -A {absolute,relative,type-relative}, --agent-index {absolute,relative,type-relative}
                                        absolute == node_id, e.g. Agent-0, Agent-2, Agent-4- absolute index of the agent regardless of cgroups masking.
                                                This is a monotonically increasing number that is incremented for every folder in /sys/class/kfd/kfd/topology/nodes.
                                            relative == logical_node_id,
                                                e.g. Agent-0, Agent-1, Agent-2- relative index of the agent accounting for cgroups masking.
                                                This is a monotonically increasing number which is incremented for every folder in /sys/class/kfd/kfd/topology/nodes/ whose properties file was non-empty.
                                            type-relative == logical_node_type_id,
                                                e.g. CPU-0, GPU-0, GPU-1- relative index of the agent accounting for cgroups masking where indexing starts at zero for each agent type.
                                                It is a monotonically increasing number for each agent type and is incremented for every type folder in /sys/class/kfd/kfd/topology/nodes/ whose properties file is non-empty.
                                                If agent-index is not provided then the default value for it is relative.
  --disable-signal-handlers [BOOL]      Enables the signal handlers in the rocprofv3 tool.
                                                When --disable-signal-handlers is set to true,
                                                and application has its signal handler on SIGSEGV or similar installed,
                                                then its signal handler will be used, not the rocprofv3 signal handler.
                                                Note: glog still installs signal handlers which provide backtraces
  --process-sync [BOOL]                 Enables the process synchronization in the rocprofv3 tool finalization stage.
                                                When --process-sync is set to true,
                                                and rocprofv3 tool will force process to wait for its peer processes finishing write the trace data,
                                                then they proceed.
                                                Note: some workloads will teminate the process group when one of the process is finished
  --minimum-output-data KB              Output files are generated only if output data size > minimum output data".
                                                It can be used for controlling the generation of output files so that user don't recieve empty files.
                                                The input is in KB units.
  -p PID, --pid PID, --attach PID       Attach to a target process by pid and execute as a tool from within said process.
  --attach-duration-msec ATTACH_DURATION_MSEC
                                        When --pid is used, sets the amount of time in milliseconds the profiler will be attached before detaching. When unset, the profiler will wait until Enter is pressed to detach.

Advanced Thread Trace (ATT) options:
  --advanced-thread-trace [BOOL], --att [BOOL]
                                        Enables thread trace
  --att-library-path ATT_LIBRARY_PATH [ATT_LIBRARY_PATH ...]
                                        Search path to decoder library.
  --att-target-cu ATT_TARGET_CU         Target compute unit ID (or WGP). Default 1
  --att-simd-select ATT_SIMD_SELECT     Bitmask of SIMDs to enable (gfx9) or SIMD ID (gfx10+). Default 0xF
  --att-consecutive-kernels ATT_CONSECUTIVE_KERNELS
                                        Consecutive kernels to profile with ATT. Default 0
  --att-buffer-size ATT_BUFFER_SIZE     Thread trace buffer size. Default 256MB
  --att-shader-engine-mask ATT_SHADER_ENGINE_MASK
                                        Bitmask of shader engines to enable. Default 0x1
  --att-gpu-index ATT_GPU_INDEX         Comma-separated list of GPU index(es) to enable thread trace. Default: All
  --att-perfcounters ATT_PERFCOUNTERS   (gfx9) List of performance counters, and optionally their SIMD mask.
  --att-perfcounter-ctrl ATT_PERFCOUNTER_CTRL
                                        (gfx9) Integer in [1,32] range specifying collection period. 0 = disabled.
  --att-activity ATT_ACTIVITY           (gfx9) Collect HW activity counters. Integer in [1,16] range specifying collection period. Recommended: 8
  --att-serialize-all [BOOL]            Serialize all kernels, not just the traced ones.

rocprofv3 requires double-hyphen (--) before the application to be executed, e.g.

    $ rocprofv3 [<rocprofv3-option> ...] -- <application> [<application-arg> ...]
    $ rocprofv3 --hip-trace -- ./myapp -n 1

For MPI applications (or other job launchers such as SLURM), place rocprofv3 inside the job launcher:

    $ mpirun -n 4 rocprofv3 --hip-trace -- ./mympiapp

For attachment profiling of running processes:

    $ rocprofv3 --attach <PID> --hip-trace --kernel-trace
    $ rocprofv3 --attach 1234 --attach-duration-msec 10 --hsa-trace
stderr:
[empty]<\observation|>

<|thought|>先固定算子契约：E4M3 FP8 输入，每个 K 方向连续 32 元素一个 E8M0 scale，FP32 累加、BF16 输出，A[M,K]、B[N,K]，计算 A·Bᵀ；量化/布局准备不计入 GEMM。Torch 是否有原生等价路径要先验证，不能用普通 FP8 冒充 MXFP8。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
mkdir -p mxfp8_8192/{artifacts,results,plots,profiles,sources}
git status --short > mxfp8_8192/artifacts/initial-status.txt
git diff --binary > mxfp8_8192/artifacts/initial.patch
for p in /home/yuxu/flydsl-examples /home/yuxu/FlyDSL /home/yuxu/pytorch /home/yuxu/aiter; do echo "$p"; git -C "$p" rev-parse HEAD; git -C "$p" status --short | head -20; done > mxfp8_8192/artifacts/dependency-git.txt
grep -nE 'mxfp|scale|def |pipeline|stages|mma' /home/yuxu/flydsl-examples/kernels/scaled_gemm_gfx950.py | head -110
find /home/yuxu/FlyDSL -type f -name '*.py' | xargs grep -l -E 'e8m0|E8M0|mxfp8|MXFP8' | head -50
grep -R -n 'mxfp8\|MXFP8' /home/yuxu/pytorch/aten/src/ATen/native/{cuda,hip} 2>/dev/null | head -60
find /opt/rocm /home/yuxu/rocm-systems-decoder -iname '*att*' -o -iname '*decoder*' 2>/dev/null | head -50
python - <<'PY'
import requests,pathlib
urls={
"mi355x":"https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html",
"cdna4":"https://rocm.blogs.amd.com/software-tools-optimization/amd-cdna4/README.html",
"flydsl":"https://api.github.com/repos/ROCm/FlyDSL/contents/examples",
}
from bs4 import BeautifulSoup
for name,url in urls.items():
    r=requests.get(url,timeout=30)
    text=BeautifulSoup(r.text,"html.parser").get_text(" ",strip=True) if name!="flydsl" else r.text
    pathlib.Path(f"mxfp8_8192/sources/{name}.txt").write_text(f"URL: {url}\nHTTP: {r.status_code}\nRetrieved: 2026-09-13\n{text}")
    print(name, r.status_code, len(text))
    for term in ["FP8","FP4","MXFP","TFLOP","9.2","4.6"]:
        pos=text.find(term)
        if pos>=0: print(text[max(0,pos-200):pos+500])
PY
```
<\action_input|>

<|observation|>command failed
returncode: 1
stdout:
46:    stages: fx.Constexpr[int]
56:    mma_m: fx.Constexpr[int]
57:    mma_n: fx.Constexpr[int]
58:    mma_k: fx.Constexpr[int]
95:def mxfp8_scale_stage_bytes(rows, block_k, block_threads):
102:def uses_lds_mxfp8_scales(param):
108:def async_load_mxfp8_scales(scale, lds_base, tid, outer_offset, outer_bound, k_begin, rows, param):
110:    scale_k = param.block_k // MXFP8_BLOCK_SIZE
111:    words_per_row = scale_k // 4
112:    stage_bytes = mxfp8_scale_stage_bytes(rows, param.block_k, param.block_threads)
116:    stride = fx.Int32(fx.get_scalar(scale.stride[0]))
122:        src = fx.make_view(fx.get_iter(scale) + offset, layout)
129:def async_load_mxfp8_scale_chunk(
130:    scale, lds_base, tid, outer_offset, outer_bound, k_begin, k_end, rows, chunk_k, param,
132:    """Coalesce scale traffic across K tiles; the caller fences the whole chunk.
139:    scale_k = chunk_k // MXFP8_BLOCK_SIZE
140:    words_per_row = scale_k // 4
141:    stage_bytes = mxfp8_scale_stage_bytes(rows, chunk_k, param.block_threads)
145:    stride = fx.Int32(fx.get_scalar(scale.stride[0]))
152:        src = fx.make_view(fx.get_iter(scale) + safe_row * stride + safe_sk, layout)
157:def make_scaled_gemm_gfx950_param(
163:    stages: int = 2,
173:    mma_m: int = 16,
174:    mma_n: int = 16,
175:    mma_k: int = 128,
181:    if block_m <= 0 or block_n <= 0 or block_k <= 0 or stages <= 0 or split_k <= 0:
182:        raise ValueError("block_m, block_n, block_k, stages, and split_k must be positive")
183:    if (mma_m, mma_n, mma_k) not in ((16, 16, 128), (32, 32, 64)):
184:        raise ValueError("the gfx950 layout kernel requires mma=16x16x128 or 32x32x64")
185:    if stages < 2:
186:        raise ValueError("stages must be at least 2 for the staged LDS pipeline")
202:        assert stages == 2
206:        mma_m_half_repeat = half_block_m // m_waves // mma_m
207:        mma_n_half_repeat = half_block_n // n_waves // mma_n
208:        assert mma_m_half_repeat * m_waves * mma_m == half_block_m
209:        assert mma_n_half_repeat * n_waves * mma_n == half_block_n
210:        stg_size_per_m_step = m_waves * mma_m * half_block_n
220:    smem_bytes = stages * (block_m + block_n) * block_k * in_dbytes
226:                mxfp8_scale_stage_bytes(block_m // 2, block_k * MXFP8_HTI_SCALE_CHUNK_TILES, block_threads)
227:                + mxfp8_scale_stage_bytes(block_n // 2, block_k * MXFP8_HTI_SCALE_CHUNK_TILES, block_threads)
230:            smem_bytes += stages * parts * (
231:                mxfp8_scale_stage_bytes(block_m // parts, block_k, block_threads)
232:                + mxfp8_scale_stage_bytes(block_n // parts, block_k, block_threads)
243:            f"stages={stages}, block_m={block_m}, block_n={block_n}, "
300:    scale_load_iters = 0
303:        scale_load_iters = parts * (
304:            mxfp8_scale_stage_bytes(block_m // parts, block_k, block_threads)
305:            + mxfp8_scale_stage_bytes(block_n // parts, block_k, block_threads)
307:    assert (stages - 2) * (ldg_a_iters + ldg_b_iters + scale_load_iters) < 63
308:    mma_m_repeat = block_m // m_waves // mma_m
309:    mma_n_repeat = block_n // n_waves // mma_n
310:    mma_k_repeat = block_k // k_waves // mma_k
311:    if mma_m_repeat * m_waves * mma_m != block_m:
313:            "block_m must be divisible by m_waves * mma_m: "
314:            f"block_m={block_m}, m_waves={m_waves}, mma_m={mma_m}, "
315:            f"mma_m_repeat={mma_m_repeat}, covered_m={mma_m_repeat * m_waves * mma_m}"
317:    if mma_n_repeat * n_waves * mma_n != block_n:
319:            "block_n must be divisible by n_waves * mma_n: "
320:            f"block_n={block_n}, n_waves={n_waves}, mma_n={mma_n}, "
321:            f"mma_n_repeat={mma_n_repeat}, covered_n={mma_n_repeat * n_waves * mma_n}"
323:    if mma_k_repeat * k_waves * mma_k != block_k:
325:            "block_k must be divisible by k_waves * mma_k: "
326:            f"block_k={block_k}, k_waves={k_waves}, mma_k={mma_k}, "
327:            f"mma_k_repeat={mma_k_repeat}, "
328:            f"covered_k={mma_k_repeat * k_waves * mma_k}"
336:        stages=stages,
354:        mma_m=mma_m,
355:        mma_n=mma_n,
356:        mma_k=mma_k,
360:def make_scaled_gemm_gfx950_kernel_name(param: ScaledGemmGfx950Param):
361:    dtype_str = "mxfp8" if param.in_dtype_id == SCALED_GEMM_DTYPE_MXFP8 else "fp8"
363:    name = f"hgemm_{dtype_str}{out_suffix}_t{param.block_m}x{param.block_n}x{param.block_k}x{param.stages}"
375:def make_gemm_ab_lds_layouts(rows_a, rows_b, block_k, a_is_transposed, b_is_transposed):
382:def make_gemm_ab_load_context(
384:    tiled_mma,
415:        thr_copy_a=fx.make_tiled_copy_A(a_tiled_copy_atom, tiled_mma).get_slice(copy_tid),
416:        thr_copy_b=fx.make_tiled_copy_B(b_tiled_copy_atom, tiled_mma).get_slice(copy_tid),
420:def make_scaled_tiled_mma(param: ScaledGemmGfx950Param):
421:    mma_atom = fx.make_mma_atom(
422:        fx.rocdl.cdna4.MFMA_Scale(param.mma_m, param.mma_n, param.mma_k, fx.Float8E4M3FN)
424:    if const_expr(param.mma_k == 128):
426:    elif const_expr(param.mma_k == 64):
429:            # 32-element scale groups (the PTPC path can permute K freely).
434:        assert False, f"unsupported MFMA_Scale MNK {(param.mma_m, param.mma_n, param.mma_k)}"
435:    tiled_mma = fx.make_tiled_mma(
436:        mma_atom,
443:    return tiled_mma
446:def mxfp8_gemm(
450:    scale_a,
451:    scale_b,
459:    scales_are_fragments=False,
461:    """Apply one MMA K step with unshuffled [outer, K // 32] E8M0 scales.
463:    For both supported MFMA shapes, lane % mma_m selects the row/column
464:    and lane // mma_m selects its 32-element K scale group. This scale
466:    opsel=0 consumes the low byte of each lane's i32 scale operand.
467:    HTI passes register scale fragments so each A/B scale can be reused
470:    mma_atom = fx.make_mma_atom(
471:        fx.rocdl.cdna4.MFMA_Scale(param.mma_m, param.mma_n, param.mma_k, fx.Float8E4M3FN)
477:    scale_lane = lane % param.mma_m
478:    scale_group = lane // param.mma_m
479:    scale_k = k_offset // MXFP8_BLOCK_SIZE + scale_group
481:    a_scales = []
483:        if const_expr(scales_are_fragments):
484:            a_scales.append(scale_a[mi])
486:            row = m_offset + (mi * param.m_waves + wave_m) * param.mma_m + scale_lane
488:            a_scales.append(scale_a[safe_row, scale_k].to(fx.Int32))
489:    b_scales = []
491:        if const_expr(scales_are_fragments):
492:            b_scales.append(scale_b[ni])
494:            col = n_offset + (ni * param.n_waves + wave_n) * param.mma_n + scale_lane
/home/yuxu/FlyDSL/build-fly/python_packages/flydsl/expr/numeric.py
/home/yuxu/FlyDSL/build-fly/python_packages/flydsl/expr/rocdl/__init__.py
/home/yuxu/FlyDSL/build-fly/python_packages/flydsl/expr/rocdl/cdna5.py
/home/yuxu/FlyDSL/build-fly/python_packages/flydsl/expr/typing.py
/home/yuxu/FlyDSL/build-fly/python_packages/flydsl/expr/utils/arith.py
/home/yuxu/FlyDSL/kernels/attention/flash_attn_utils.py
/home/yuxu/FlyDSL/kernels/attention/qk_norm_rope_quant.py
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py
/home/yuxu/FlyDSL/kernels/gemm/gemm_common_gfx1250.py
/home/yuxu/FlyDSL/kernels/gemm/mxfp4_preshuffle.py
/home/yuxu/FlyDSL/kernels/mega_moe/gemm2.py
/home/yuxu/FlyDSL/kernels/mega_moe/gemm_util.py
/home/yuxu/FlyDSL/kernels/mega_moe/mega_moe_stage2.py
/home/yuxu/FlyDSL/kernels/mega_moe/quant.py
/home/yuxu/FlyDSL/kernels/moe/moe_2stage_a16wmix/gemm1.py
/home/yuxu/FlyDSL/kernels/moe/moe_2stage_a16wmix/gemm2.py
/home/yuxu/FlyDSL/kernels/moe/moe_2stage_a16wmix/utils.py
/home/yuxu/FlyDSL/kernels/moe/moe_a8w4_mxscale_gfx1250.py
/home/yuxu/FlyDSL/kernels/moe/moe_gemm_2stage/moe_reduce.py
/home/yuxu/FlyDSL/kernels/moe/mxfp_moe/gemm1.py
/home/yuxu/FlyDSL/kernels/moe/mxfp_moe/gemm2.py
/home/yuxu/FlyDSL/kernels/moe/mxfp_moe/mxfp4_gemm_common.py
/home/yuxu/FlyDSL/python/flydsl/expr/numeric.py
/home/yuxu/FlyDSL/python/flydsl/expr/rocdl/__init__.py
/home/yuxu/FlyDSL/python/flydsl/expr/rocdl/cdna5.py
/home/yuxu/FlyDSL/python/flydsl/expr/typing.py
/home/yuxu/FlyDSL/python/flydsl/expr/utils/arith.py
/home/yuxu/FlyDSL/tests/kernels/moe_a16wmix_host.py
/home/yuxu/FlyDSL/tests/kernels/test_fp4_gemm_4wave.py
/home/yuxu/FlyDSL/tests/kernels/test_gemm_fp8fp4_gfx1250.py
/home/yuxu/FlyDSL/tests/kernels/test_gfx1250_atoms_device.py
/home/yuxu/FlyDSL/tests/kernels/test_mega_moe_v2.py
/home/yuxu/FlyDSL/tests/kernels/test_moe_a8w4_mxscale_gfx1250.py
/home/yuxu/FlyDSL/tests/kernels/test_moe_gemm.py
/home/yuxu/FlyDSL/tests/kernels/test_preshuffle_gemm.py
/home/yuxu/FlyDSL/tests/kernels/test_ref.py
/home/yuxu/FlyDSL/tests/kernels/utils/gemm_common_utils.py
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py
/home/yuxu/FlyDSL/thirdparty/tvm-ffi/python/tvm_ffi/__init__.py
/home/yuxu/FlyDSL/thirdparty/tvm-ffi/python/tvm_ffi/_dtype.py
/home/yuxu/FlyDSL/thirdparty/tvm-ffi/python/tvm_ffi/cpp/dtype.py
/home/yuxu/FlyDSL/thirdparty/tvm-ffi/python/tvm_ffi/utils/_build_optional_torch_c_dlpack.py
/home/yuxu/FlyDSL/thirdparty/tvm-ffi/tests/python/test_dtype.py
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:120:// scaling=MXFP8
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:137:    TORCH_CHECK_VALUE(is_2d_2d || is_2d_3d, "MXFP8 grouped GEMM currently only supports 2d-2d and 2d-3d cases");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:138:    TORCH_CHECK_VALUE(offs.has_value(), "MXFP8 2d-2d and 2d-3d grouped GEMMs requires offsets");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:139:    TORCH_CHECK_VALUE(out.scalar_type() == at::kBFloat16, "Only bf16 out_dtype is supported for MXFP8 grouped gemm");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:140:    // MXFP8 expects float8_e8m0fnu scales.
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:142:        "For MXFP8 grouped gemm, both scales must be float8_e8m0fnu tensors.");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:145:        "For ROCM MXFP8 grouped gemm, both scale swizzle types must be SWIZZLE_NONE");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:148:        "For CUDA MXFP8 grouped gemm, both scale swizzle types must be SWIZZLE_32_4_4");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:161:    TORCH_CHECK_NOT_IMPLEMENTED(false, "mxfp8_mxfp8 grouped gemm requires compile with USE_MSLK");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:373:    // For MXFP8, 2d tensors have variable size groups represented as subtensors,
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:393:    // For MXFP8, 3d tensors have static group sizes (stack of 2d tensors),
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:400:    // We'll need to support 3d-3d and 3d-2d cases once mxfp8/nvfp4 grouped gemm supports them.
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:538:  // NOTE: mxfp8 x mxfp8 requires (and asserts later) that offsets is present.
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:546:  // MXFP8 expects float8_e8m0fnu scales.
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:550:      "For FP8 tensorwise and rowwise, both scales must both be float32 tensors. For MXFP8, scales must both be float8_e8m0fnu tensors.");
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:562:  // MXFP8 grouped GEMM dispatching
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:585:  // If we're not MXFP8, then we're row-wise scaling.
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:603:  { "mxfp8_mxfp8", scaled_blas::check_mxfp8_recipe, ScaledGemmImplementation::MXFP8_MXFP8},
/home/yuxu/pytorch/aten/src/ATen/native/cuda/GroupedBlas.cpp:693:    case ScaledGemmImplementation::MXFP8_MXFP8: {
/home/yuxu/pytorch/aten/src/ATen/native/cuda/ScaledBlas.cpp:705:  { "mxfp8_mxfp8", scaled_blas::check_mxfp8_recipe, ScaledGemmImplementation::MXFP8_MXFP8},
/home/yuxu/pytorch/aten/src/ATen/native/cuda/ScaledBlas.cpp:1055:_scaled_mxfp8_mxfp8(
/home/yuxu/pytorch/aten/src/ATen/native/cuda/ScaledBlas.cpp:1265:    {ScaledGemmImplementation::MXFP8_MXFP8, 1},
/home/yuxu/pytorch/aten/src/ATen/native/cuda/ScaledBlas.cpp:1278:        check_impl != ScaledGemmImplementation::MXFP8_MXFP8 &&
/home/yuxu/pytorch/aten/src/ATen/native/cuda/ScaledBlas.cpp:1478:  } else if (gemm_impl == ScaledGemmImplementation::MXFP8_MXFP8) {
/home/yuxu/pytorch/aten/src/ATen/native/cuda/ScaledBlas.cpp:1479:    _scaled_mxfp8_mxfp8(mat_a, mat_b, scale_a[0], swizzle_a_enum[0], scale_b[0], swizzle_b_enum[0], bias_opt, out_dtype_, out_mut);
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:121:// scaling=MXFP8
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:138:    TORCH_CHECK_VALUE(is_2d_2d || is_2d_3d, "MXFP8 grouped GEMM currently only supports 2d-2d and 2d-3d cases");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:139:    TORCH_CHECK_VALUE(offs.has_value(), "MXFP8 2d-2d and 2d-3d grouped GEMMs requires offsets");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:140:    TORCH_CHECK_VALUE(out.scalar_type() == at::kBFloat16, "Only bf16 out_dtype is supported for MXFP8 grouped gemm");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:141:    // MXFP8 expects float8_e8m0fnu scales.
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:143:        "For MXFP8 grouped gemm, both scales must be float8_e8m0fnu tensors.");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:146:        "For ROCM MXFP8 grouped gemm, both scale swizzle types must be SWIZZLE_NONE");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:149:        "For CUDA MXFP8 grouped gemm, both scale swizzle types must be SWIZZLE_32_4_4");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:162:    TORCH_CHECK_NOT_IMPLEMENTED(false, "mxfp8_mxfp8 grouped gemm requires compile with USE_MSLK");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:374:    // For MXFP8, 2d tensors have variable size groups represented as subtensors,
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:394:    // For MXFP8, 3d tensors have static group sizes (stack of 2d tensors),
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:401:    // We'll need to support 3d-3d and 3d-2d cases once mxfp8/nvfp4 grouped gemm supports them.
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:539:  // NOTE: mxfp8 x mxfp8 requires (and asserts later) that offsets is present.
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:547:  // MXFP8 expects float8_e8m0fnu scales.
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:551:      "For FP8 tensorwise and rowwise, both scales must both be float32 tensors. For MXFP8, scales must both be float8_e8m0fnu tensors.");
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:563:  // MXFP8 grouped GEMM dispatching
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:586:  // If we're not MXFP8, then we're row-wise scaling.
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:604:  { "mxfp8_mxfp8", scaled_blas::check_mxfp8_recipe, ScaledGemmImplementation::MXFP8_MXFP8},
/home/yuxu/pytorch/aten/src/ATen/native/hip/GroupedBlas.cpp:694:    case ScaledGemmImplementation::MXFP8_MXFP8: {
/home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp:706:  { "mxfp8_mxfp8", scaled_blas::check_mxfp8_recipe, ScaledGemmImplementation::MXFP8_MXFP8},
/home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp:1056:_scaled_mxfp8_mxfp8(
/home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp:1266:    {ScaledGemmImplementation::MXFP8_MXFP8, 1},
/home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp:1279:        check_impl != ScaledGemmImplementation::MXFP8_MXFP8 &&
/home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp:1479:  } else if (gemm_impl == ScaledGemmImplementation::MXFP8_MXFP8) {
/home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp:1480:    _scaled_mxfp8_mxfp8(mat_a, mat_b, scale_a[0], swizzle_a_enum[0], scale_b[0], swizzle_b_enum[0], bias_opt, out_dtype_, out_mut);
/home/yuxu/rocm-systems-decoder
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/.gitattributes
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/lib/librocprof-trace-decoder.a
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/lib/librocprof-trace-decoder.so
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/lib/librocprof-trace-decoder.so.0.2
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/lib/librocprof-trace-decoder.so.0.2.2
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/CMakeFiles/Export/e25b6215ce0491b040bc4db872b6bf91/rocprof-trace-decoder-targets-release.cmake
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/CMakeFiles/Export/e25b6215ce0491b040bc4db872b6bf91/rocprof-trace-decoder-targets.cmake
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/CMakeFiles/rocprof-trace-decoder-objects.dir
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/CMakeFiles/rocprof-trace-decoder-objects.dir/rocprof_trace_decoder.cpp.o
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/CMakeFiles/rocprof-trace-decoder-static.dir
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/CMakeFiles/rocprof-trace-decoder.dir
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/rocprof-trace-decoder-config-version.cmake
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/rocprof-trace-decoder-config.cmake
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/source/rocprof-trace-decoder-targets.cmake
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/cmake/rocprof-trace-decoder-config.cmake.in
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/include/rocprof_trace_decoder
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/include/rocprof_trace_decoder/rocprof_trace_decoder.h
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/include/rocprof_trace_decoder/trace_decoder_instrument.h
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/include/rocprof_trace_decoder/trace_decoder_types.h
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/python/att_tool.py
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/python/rocprof_trace_decoder
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/python/rocprof_trace_decoder/__pycache__/att.cpython-312.pyc
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/python/rocprof_trace_decoder/att.py
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/source/rocprof_trace_decoder.cpp
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/test/att_tool_test.py
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/test/control/mi300_template_attention
/home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/test/data/mi300_template_attention.tar.gz
/home/yuxu/rocm-systems-decoder/pydeps/elftools/ehabi/__pycache__/decoder.cpython-312.pyc
/home/yuxu/rocm-systems-decoder/pydeps/elftools/ehabi/decoder.py
stderr:
Traceback (most recent call last):
  File "<stdin>", line 7, in <module>
ModuleNotFoundError: No module named 'bs4'<\observation|>

<|thought|>网页抓取因缺少 HTML 解析库中断，改用标准库提取，不影响 GPU 环境。已经找到本地可运行的 MXFP8 FlyDSL 实现，将做独立快照作为 M0，而不是声称从零编写或沿用历史跑分。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
sed -n '1,260p' /home/yuxu/flydsl-examples/kernels/scaled_gemm_gfx950.py
sed -n '420,590p' /home/yuxu/flydsl-examples/kernels/scaled_gemm_gfx950.py
grep -n '^def \|MXFP8\|mxfp8' /home/yuxu/flydsl-examples/test_scaled_gemm_gfx950.py | head -100
tail -220 /home/yuxu/flydsl-examples/kernels/scaled_gemm_gfx950.py
sed -n '1050,1135p' /home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp
find /home/yuxu/aiter/3rdparty/composable_kernel/example -iname '*mx*'; find /home/yuxu/PeakGemm -maxdepth 3 -type f | head -30
python - <<'PY'
import requests,pathlib,re,html
urls={
"mi355x":"https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html",
"cdna4":"https://rocm.blogs.amd.com/software-tools-optimization/amd-cdna4/README.html",
"flydsl_examples":"https://api.github.com/repos/ROCm/FlyDSL/contents/examples",
}
for name,url in urls.items():
    try:
        r=requests.get(url,timeout=30)
        t=html.unescape(re.sub('<[^>]+>',' ',r.text))
        t=re.sub(r'\s+',' ',t)
        pathlib.Path(f"mxfp8_8192/sources/{name}.txt").write_text(f"URL: {url}\nHTTP: {r.status_code}\nRetrieved: 2026-09-13\n{t}")
        print(name,r.status_code,len(t))
        for term in ["FP8","FP4","MXFP","TFLOP"]:
            for m in list(re.finditer(term,t))[:3]: print(t[max(0,m.start()-100):m.start()+300])
    except Exception as e: print(name,str(e))
PY
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
from dataclasses import dataclass
from typing import Any, Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.runtime.device import get_rocm_arch

from .common import run_cached
from .gemm_a16w16_gfx950_utils import (
    GFX950_DMA_BYTES,
    GFX950_WAVE_SIZE,
    SPLIT_K_SEMAPHORE_MAX_LEN,
    BlockSwizzle,
    SplitKProtocol,
    get_wave_lds_offset,
    make_fp8_lds_layout,
    wait_vmcnt_and_barrier,
)
from .gemm_a16w16_gfx950 import (
    _dynamic_tensor_arg,
    async_load_operand,
    get_split_k_buffers,
    write_cshuffle_vec_to_global,
)


SCALED_GEMM_DTYPE_FP32 = 1
SCALED_GEMM_DTYPE_BF16 = 2
SCALED_GEMM_DTYPE_FP8 = 4
SCALED_GEMM_DTYPE_MXFP8 = 5
MXFP8_BLOCK_SIZE = 32
# Two four-tile buffers occupy the same LDS as one eight-tile buffer.
MXFP8_HTI_SCALE_CHUNK_TILES = 4
MXFP8_HTI_SCALE_BUFFERS = 2


@fx.struct
class ScaledGemmGfx950Param:
    in_dtype_id: fx.Constexpr[int]
    out_dtype_id: fx.Constexpr[int]
    block_m: fx.Constexpr[int]
    block_n: fx.Constexpr[int]
    block_k: fx.Constexpr[int]
    stages: fx.Constexpr[int]
    is_split_k: fx.Constexpr[bool]
    m_waves: fx.Constexpr[int]
    n_waves: fx.Constexpr[int]
    k_waves: fx.Constexpr[int]
    group_m: fx.Constexpr[int]
    use_half_tile_interleaved: fx.Constexpr[bool]
    a_is_transposed: fx.Constexpr[bool]
    b_is_transposed: fx.Constexpr[bool]
    has_bias: fx.Constexpr[bool]
    mma_m: fx.Constexpr[int]
    mma_n: fx.Constexpr[int]
    mma_k: fx.Constexpr[int]
    # derived params
    async_load_bytes: fx.Constexpr[int]
    in_data_bytes: fx.Constexpr[int]
    out_data_bytes: fx.Constexpr[int]
    cshuffle_r2g_vec_size: fx.Constexpr[int]
    ldg_x_threads: fx.Constexpr[int]
    block_threads: fx.Constexpr[int]
    ldg_a_iters: fx.Constexpr[int]
    ldg_b_iters: fx.Constexpr[int]


@dataclass(slots=True, kw_only=True, eq=False)
class GemmABLoadContext:
    wave_offset: Any
    tid: Any
    ks_begin: Any
    param: ScaledGemmGfx950Param
    async_g2s_copy_atom: Any
    a_s2r_copy_atom: Any
    b_s2r_copy_atom: Any
    thr_copy_a: Any
    thr_copy_b: Any


@dataclass(slots=True, kw_only=True, eq=False)
class AsyncLoadOperand:
    context: GemmABLoadContext
    src_base: Any
    lds_layout: Any
    outer_tile_size: Any
    outer_bound: Any
    leading_stride: Any
    load_iters: Any
    is_k_major: Any


def mxfp8_scale_stage_bytes(rows, block_k, block_threads):
    # A complete 32-bit DMA per thread, padding the last workgroup-sized
    # chunk. Extra lanes duplicate valid rows rather than reading out of bounds.
    workgroup_bytes = block_threads * 4
    return (rows * (block_k // MXFP8_BLOCK_SIZE) + workgroup_bytes - 1) // workgroup_bytes * workgroup_bytes


def uses_lds_mxfp8_scales(param):
    # Four E8M0 bytes cover 128 K elements. K=64 tiles keep scalar loads:
    # their two-byte rows/tile offsets need not satisfy dword DMA alignment.
    return param.in_dtype_id == SCALED_GEMM_DTYPE_MXFP8 and param.block_k % 128 == 0


def async_load_mxfp8_scales(scale, lds_base, tid, outer_offset, outer_bound, k_begin, rows, param):
    """Stage four E8M0 bytes/lane with the same completion protocol as A/B."""
    scale_k = param.block_k // MXFP8_BLOCK_SIZE
    words_per_row = scale_k // 4
    stage_bytes = mxfp8_scale_stage_bytes(rows, param.block_k, param.block_threads)
    atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
    layout = fx.make_layout(4, 1)
    wave_offset = fx.Int32(get_wave_lds_offset(tid, 4))
    stride = fx.Int32(fx.get_scalar(scale.stride[0]))
    for i in range_constexpr(stage_bytes // (param.block_threads * 4)):
        word = i * param.block_threads + tid
        row = outer_offset + (word // words_per_row) % rows
        safe_row = (row < outer_bound).select(row, 0)
        offset = safe_row * stride + k_begin // MXFP8_BLOCK_SIZE + word % words_per_row * 4
        src = fx.make_view(fx.get_iter(scale) + offset, layout)
        dst = fx.make_view(lds_base + wave_offset + i * param.block_threads * 4, layout)
        rocdl.sched_barrier(0)
        fx.copy_atom_call(atom, src, dst)
        rocdl.sched_barrier(0)


def async_load_mxfp8_scale_chunk(
    scale, lds_base, tid, outer_offset, outer_bound, k_begin, k_end, rows, chunk_k, param,
):
    """Coalesce scale traffic across K tiles; the caller fences the whole chunk.

    A short final chunk may extend past this split's K end. Its unused dwords
    duplicate a valid address, never issue an out-of-bounds global read.
    k_begin/k_end are 128-element aligned, so each valid dword is wholly valid.
    Unlike per-tile DMA, no per-instruction scheduler fences are needed here.
    """
    scale_k = chunk_k // MXFP8_BLOCK_SIZE
    words_per_row = scale_k // 4
    stage_bytes = mxfp8_scale_stage_bytes(rows, chunk_k, param.block_threads)
    atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
    layout = fx.make_layout(4, 1)
    wave_offset = fx.Int32(get_wave_lds_offset(tid, 4))
    stride = fx.Int32(fx.get_scalar(scale.stride[0]))
    for i in range_constexpr(stage_bytes // (param.block_threads * 4)):
        word = i * param.block_threads + tid
        row = outer_offset + (word // words_per_row) % rows
        safe_row = (row < outer_bound).select(row, 0)
        sk = k_begin // MXFP8_BLOCK_SIZE + word % words_per_row * 4
        safe_sk = (sk < k_end // MXFP8_BLOCK_SIZE).select(sk, 0)
        src = fx.make_view(fx.get_iter(scale) + safe_row * stride + safe_sk, layout)
        dst = fx.make_view(lds_base + wave_offset + i * param.block_threads * 4, layout)
        fx.copy_atom_call(atom, src, dst)


def make_scaled_gemm_gfx950_param(
    in_dtype_id: int = SCALED_GEMM_DTYPE_FP8,
    out_dtype_id: int = SCALED_GEMM_DTYPE_BF16,
    block_m: int = 256,
    block_n: int = 256,
    block_k: int = 128,
    stages: int = 2,
    split_k: int = 1,
    m_waves: int = 2,
    n_waves: int = 4,
    k_waves: int = 1,
    group_m: int = 0,
    use_half_tile_interleaved: bool = False,
    a_is_transposed: bool = False,
    b_is_transposed: bool = True,
    has_bias: bool = False,
    mma_m: int = 16,
    mma_n: int = 16,
    mma_k: int = 128,
) -> ScaledGemmGfx950Param:
    if in_dtype_id not in (SCALED_GEMM_DTYPE_FP8, SCALED_GEMM_DTYPE_MXFP8):
        raise ValueError(f"unsupported in_dtype_id={in_dtype_id}")
    if out_dtype_id not in (SCALED_GEMM_DTYPE_BF16, SCALED_GEMM_DTYPE_FP32):
        raise ValueError(f"unsupported out_dtype_id={out_dtype_id} for in_dtype_id={in_dtype_id}")
    if block_m <= 0 or block_n <= 0 or block_k <= 0 or stages <= 0 or split_k <= 0:
        raise ValueError("block_m, block_n, block_k, stages, and split_k must be positive")
    if (mma_m, mma_n, mma_k) not in ((16, 16, 128), (32, 32, 64)):
        raise ValueError("the gfx950 layout kernel requires mma=16x16x128 or 32x32x64")
    if stages < 2:
        raise ValueError("stages must be at least 2 for the staged LDS pipeline")
    if m_waves <= 0 or n_waves <= 0 or k_waves <= 0:
        raise ValueError("m_waves, n_waves, and k_waves must be positive")
    if m_waves * n_waves * k_waves > 16:
        raise ValueError("the workgroup cannot contain more than 16 waves")
    if group_m < 0:
        raise ValueError("group_m must be non-negative")
    in_dbytes = 1
    out_dbytes = 4 if out_dtype_id == SCALED_GEMM_DTYPE_FP32 else 2
    block_threads = m_waves * n_waves * k_waves * GFX950_WAVE_SIZE
    max_cshuffle_r2g_vec_size = 16 // out_dbytes
    if use_half_tile_interleaved:
        if k_waves != 1:
            raise ValueError("half-tile interleaved does not support slice-K")
        half_block_m = block_m // 2
        half_block_n = block_n // 2
        assert stages == 2
        assert m_waves == 2 and n_waves >= 2
        assert half_block_m * 2 == block_m
        assert half_block_n * 2 == block_n
        mma_m_half_repeat = half_block_m // m_waves // mma_m
        mma_n_half_repeat = half_block_n // n_waves // mma_n
        assert mma_m_half_repeat * m_waves * mma_m == half_block_m
        assert mma_n_half_repeat * n_waves * mma_n == half_block_n
        stg_size_per_m_step = m_waves * mma_m * half_block_n
        assert stg_size_per_m_step % block_threads == 0
        stg_work_size_per_m_step = stg_size_per_m_step // block_threads
        cshuffle_r2g_vec_size = min(max_cshuffle_r2g_vec_size, stg_work_size_per_m_step)
        assert cshuffle_r2g_vec_size in (4, 8)
        assert stg_work_size_per_m_step % cshuffle_r2g_vec_size == 0
        assert half_block_n % cshuffle_r2g_vec_size == 0
    else:
        cshuffle_r2g_vec_size = min(max_cshuffle_r2g_vec_size, 4) if split_k > 1 else max_cshuffle_r2g_vec_size
        assert block_n % cshuffle_r2g_vec_size == 0
    smem_bytes = stages * (block_m + block_n) * block_k * in_dbytes
    smem_bytes = max(smem_bytes, k_waves * block_m * block_n * 2)  # cshuffle uses bf16
    if in_dtype_id == SCALED_GEMM_DTYPE_MXFP8 and block_k % 128 == 0:
        parts = 2 if use_half_tile_interleaved else 1
        if use_half_tile_interleaved and block_k == 128:
            smem_bytes += 2 * MXFP8_HTI_SCALE_BUFFERS * (
                mxfp8_scale_stage_bytes(block_m // 2, block_k * MXFP8_HTI_SCALE_CHUNK_TILES, block_threads)
                + mxfp8_scale_stage_bytes(block_n // 2, block_k * MXFP8_HTI_SCALE_CHUNK_TILES, block_threads)
            )
        else:
            smem_bytes += stages * parts * (
                mxfp8_scale_stage_bytes(block_m // parts, block_k, block_threads)
                + mxfp8_scale_stage_bytes(block_n // parts, block_k, block_threads)
            )
    arch = get_rocm_arch()
    SMEM_CAPACITY_MAP = {
        "gfx942": 65536,
        "gfx950": 163840,
    }
    smem_capacity = SMEM_CAPACITY_MAP[arch]
    if smem_bytes > smem_capacity:
        raise ValueError(
            "staged LDS buffers exceed the device shared-memory capacity: "
            f"stages={stages}, block_m={block_m}, block_n={block_n}, "
            f"block_k={block_k}, smem_bytes={smem_bytes}, "
            f"capacity={smem_capacity} for arch={arch}"
        )
    # async load check
    async_load_vec_size = GFX950_DMA_BYTES // in_dbytes
    ldg_x_threads = block_k // async_load_vec_size
    if ldg_x_threads * async_load_vec_size != block_k:
        raise ValueError(
            "block_k must be divisible by the async load vector size: "
            f"block_k={block_k}, async_load_vec_size={async_load_vec_size}, "
            f"covered_k={ldg_x_threads * async_load_vec_size}"
        )
    ldg_y_threads = block_threads // ldg_x_threads
    if ldg_y_threads * ldg_x_threads != block_threads:
        raise ValueError(
            "ldg thread layout must exactly cover the workgroup: "
            f"ldg_y_threads={ldg_y_threads}, ldg_x_threads={ldg_x_threads}, "
def make_scaled_tiled_mma(param: ScaledGemmGfx950Param):
    mma_atom = fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(param.mma_m, param.mma_n, param.mma_k, fx.Float8E4M3FN)
    )
    if const_expr(param.mma_k == 128):
        k_perm = fx.make_layout((16, 2, 4), (1, 64, 16))
    elif const_expr(param.mma_k == 64):
        if const_expr(param.in_dtype_id == SCALED_GEMM_DTYPE_MXFP8):
            # f8f6f4 packs two 16-byte strips per lane. Preserve logical
            # 32-element scale groups (the PTPC path can permute K freely).
            k_perm = fx.make_layout((16, 2, 2), (1, 32, 16))
        else:
            k_perm = fx.make_layout((32, 2), (1, 32))
    else:
        assert False, f"unsupported MFMA_Scale MNK {(param.mma_m, param.mma_n, param.mma_k)}"
    tiled_mma = fx.make_tiled_mma(
        mma_atom,
        fx.make_layout(
            (param.m_waves, param.n_waves, 1),
            (param.n_waves, 1, 0),
        ),
        fx.make_tile(None, None, k_perm),
    )
    return tiled_mma


def mxfp8_gemm(
    frag_C,
    frag_A,
    frag_B,
    scale_a,
    scale_b,
    tid,
    m_offset,
    n_offset,
    k_offset,
    m,
    n,
    param: ScaledGemmGfx950Param,
    scales_are_fragments=False,
):
    """Apply one MMA K step with unshuffled [outer, K // 32] E8M0 scales.

    For both supported MFMA shapes, lane % mma_m selects the row/column
    and lane // mma_m selects its 32-element K scale group. This scale
    mapping is independent of the FP8 operand register K permutation.
    opsel=0 consumes the low byte of each lane's i32 scale operand.
    HTI passes register scale fragments so each A/B scale can be reused
    after the corresponding LDS stage is overwritten by the next tile.
    """
    mma_atom = fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(param.mma_m, param.mma_n, param.mma_k, fx.Float8E4M3FN)
    )
    lane = tid % GFX950_WAVE_SIZE
    wave = tid // GFX950_WAVE_SIZE
    wave_m = wave // param.n_waves
    wave_n = wave % param.n_waves
    scale_lane = lane % param.mma_m
    scale_group = lane // param.mma_m
    scale_k = k_offset // MXFP8_BLOCK_SIZE + scale_group

    a_scales = []
    for mi in range_constexpr(fx.size(frag_A.shape[1]).unpack()):
        if const_expr(scales_are_fragments):
            a_scales.append(scale_a[mi])
        else:
            row = m_offset + (mi * param.m_waves + wave_m) * param.mma_m + scale_lane
            safe_row = (row < m).select(row, 0)
            a_scales.append(scale_a[safe_row, scale_k].to(fx.Int32))
    b_scales = []
    for ni in range_constexpr(fx.size(frag_B.shape[1]).unpack()):
        if const_expr(scales_are_fragments):
            b_scales.append(scale_b[ni])
        else:
            col = n_offset + (ni * param.n_waves + wave_n) * param.mma_n + scale_lane
            safe_col = (col < n).select(col, 0)
            b_scales.append(scale_b[safe_col, scale_k].to(fx.Int32))

    # Atom calls need rank-1 value vectors; coalesce only changes the view.
    for ni in range_constexpr(fx.size(frag_B.shape[1]).unpack()):
        for mi in range_constexpr(fx.size(frag_A.shape[1]).unpack()):
            fx.gemm(
                mma_atom,
                fx.coalesce(frag_C[None, mi, ni]),
                fx.coalesce(frag_A[None, mi]),
                fx.coalesce(frag_B[None, ni]),
                fx.coalesce(frag_C[None, mi, ni]),
                scale_a=a_scales[mi],
                scale_b=b_scales[ni],
            )


@flyc.kernel
def scaled_gemm_gfx950_kernel(
    out: fx.Tensor,
    a: fx.Tensor,
    b: fx.Tensor,
    scale_a: fx.Tensor,
    scale_b: fx.Tensor,
    bias: fx.Tensor,
    semaphore: fx.Tensor,
    signal: fx.Tensor,
    m: fx.Int32,
    n: fx.Int32,
    k: fx.Int32,
    split_k: fx.Int32,
    working_k: fx.Int32,
    a_leading_stride: fx.Int32,
    b_leading_stride: fx.Int32,
    param: ScaledGemmGfx950Param,
):
    tiled_mma = make_scaled_tiled_mma(param)
    is_split_k = param.is_split_k
    is_slice_k = param.k_waves > 1
    block_m = param.block_m
    block_n = param.block_n
    block_k = param.block_k
    k_waves = param.k_waves
    k_mma_iters_per_wave = block_k // (k_waves * param.mma_k)
    stages = param.stages
    block_threads = param.block_threads
    ldg_a_iters = param.ldg_a_iters
    ldg_b_iters = param.ldg_b_iters
    cshuffle_r2g_vec_size = param.cshuffle_r2g_vec_size
    elem_dtype = fx.Float8E4M3FN
    shuffle_dtype = fx.BFloat16
    global_output_dtype = fx.Float32 if const_expr(param.out_dtype_id == SCALED_GEMM_DTYPE_FP32) else shuffle_dtype
    if const_expr(is_split_k):
        splitk_protocol = SplitKProtocol(
            block_m,
            block_n,
            cshuffle_r2g_vec_size,
            param.out_data_bytes,
            block_threads,
            param.has_bias,
        )

    tid = fx.thread_idx.x
    threads_per_k_slice = param.m_waves * param.n_waves * GFX950_WAVE_SIZE
    tid_in_k_slice = tid % threads_per_k_slice
    k_wave_idx = tid // threads_per_k_slice
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    block_swizzle = BlockSwizzle(NUM_XCDS=8, NUM_PIDS_THRESHOLD=256, GROUP_M=param.group_m)
    bid_m, bid_n = block_swizzle.swizzle(num_pid_m, num_pid_n, fx.block_idx.x)
    ks_idx = fx.block_idx.y
    ks_begin = ks_idx * working_k
    ks_end = ks_begin + working_k
    ks_end = (ks_end < k).select(ks_end, k)
    k_tiles = (ks_end - ks_begin) // block_k
    block_m_offset = bid_m * block_m
    block_n_offset = bid_n * block_n

    @fx.struct
    class SharedABStorage:
        a: fx.Array[elem_dtype, stages * block_m * block_k, 16]
        b: fx.Array[elem_dtype, stages * block_n * block_k, 16]

    @fx.union
    class SharedStorage:
        ab: SharedABStorage
        c: fx.Array[shuffle_dtype, k_waves * block_m * block_n, 16]

    allocator = fx.SharedAllocator()
    storage = allocator.allocate(SharedStorage)
    smem_a = storage.ab.a.peek().ptr
    smem_b = storage.ab.b.peek().ptr
    smem_c = storage.c.peek().ptr

    a_buf = fx.rocdl.make_buffer_tensor(a, max_size=True)
    b_buf = fx.rocdl.make_buffer_tensor(b, max_size=True)
9:    pytest -q test_scaled_gemm_gfx950.py -k "mxfp8"
33:MXFP8 positive suites (``-k mxfp8``):
58:    SCALED_GEMM_DTYPE_MXFP8,
95:def _skip_if_no_fp8():
103:def _a_dma_vec_size() -> int:
107:def _skip_unsupported_accuracy_layout(args: _TestArgs):
115:def empty_layout_matrix(rows: int, cols: int, dtype: torch.dtype, is_t: bool):
121:def _fill_fp8(tensor):
128:def create_inputs(args: _TestArgs):
145:def create_outputs(args: _TestArgs):
149:def ref_func(a, b, scale_a, scale_b, bias, c):
156:def func(a, b, scale_a, scale_b, bias, c, kwargs, layout):
170:def _ptpc_scale_views(scale_a, scale_b):
174:def scaled_mm_func(a, b, scale_a_2d, scale_b_2d, c):
185:def make_triton_maxautotune_func():
205:def tensor_nbytes(tensors):
209:def get_rotary_inputs(sample_inputs, sample_outputs):
214:def kernel_kwargs(args: _TestArgs):
232:def check_acc(args: _TestArgs):
272:def test_scaled_gemm_acc_main_loop(
316:def test_scaled_gemm_acc_split_k(
357:def test_scaled_gemm_acc_mma_32x32x64(layout: str, has_bias: bool, block_k: int):
404:def test_scaled_gemm_acc_hti(
441:def test_scaled_gemm_acc_hti_out_dtype(layout: str, out_dtype: torch.dtype, has_bias: bool):
466:def test_scaled_gemm_acc_hti_mma_32x32x64(layout: str, has_bias: bool, block_k: int):
505:def test_scaled_gemm_acc_hti_split_k(
550:def _path_args(mma, mode, *, layout="nt", out_dtype=torch.bfloat16, has_bias=False):
566:def _padded_matrix(rows, cols, dtype, is_t):
577:def _exact_inputs(args, seed):
607:def _exact_reference(inputs, dtype):
615:def _check_exact_path(args, repeats=2):
654:def test_scaled_gemm_path_matrix(mma, mode, layout, out_dtype, has_bias):
682:def test_scaled_gemm_pipeline_paths(case, mode, overrides, tiles, mma, layout, request):
702:def _check_path_in_subprocess(args):
727:def gfx950_params(monkeypatch):
731:def _full_kwargs(**overrides):
758:def test_scaled_gemm_invalid_param_values(gfx950_params, override, match):
772:def test_scaled_gemm_invalid_hti_geometry(gfx950_params, override):
778:def test_scaled_gemm_unknown_option(gfx950_params):
788:def test_scaled_gemm_param_derived_fields_and_name(gfx950_params, mma, mode, out_dtype):
817:def test_scaled_gemm_rejects_k_partitioning(gfx950_params, k, override):
829:def test_scaled_gemm_shape_alignment_rejections(gfx950_params, m, n, override):
833:def test_scaled_gemm_split_k_grid_capacity(gfx950_params):
845:def test_scaled_gemm_rejects_bad_input_strides(layout, operand, fault):
874:def test_scaled_gemm_rejects_bad_api_arguments(fault):
925:def test_scaled_gemm_output_api(hti, out_dtype, out_mode):
945:def test_scaled_gemm_default_policy():
957:def test_scaled_gemm_small_m_and_minimum_n(mma, mode, m, n):
971:def test_scaled_gemm_block_swizzle_thresholds(hti, n_tiles):
980:def test_scaled_gemm_block_swizzle_non_xcd_multiple():
986:def _dispatch_param(args):
997:def test_scaled_gemm_dynamic_shape_stride_and_split_dispatch(mode):
1017:def test_scaled_gemm_stream_graph_replay(mma, mode):
1052:def test_scaled_gemm_nonsplit_does_not_allocate_sync_buffers(monkeypatch, hti):
1061:def test_scaled_gemm_repeated_bias_initialization(mode):
1071:def test_scaled_gemm_singleton_nonunit_scale_stride():
1088:def test_scaled_gemm_shape_validator_rejects_nonpositive_mn(gfx950_params, m, n):
1093:def test_scaled_gemm_rejects_unaligned_m_for_transposed_a():
1110:def test_scaled_gemm_dma_and_mma_geometry_rejections(gfx950_params, override, match):
1122:def test_scaled_gemm_vector_geometry_rejections(gfx950_params, override):
1131:def test_scaled_gemm_four_element_output_vector(mode, out_dtype):
1141:def test_scaled_gemm_dense_random_paths(mode, mma, out_dtype, layout, has_bias):
1165:def test_scaled_gemm_valid_partition_boundaries(gfx950_params, k, overrides):
1171:def test_scaled_gemm_ptpc_scale_views_and_rotary_count(monkeypatch):
1191:def test_scaled_gemm_bench_helper_smoke(monkeypatch, comparators):
1224:def test_scaled_gemm_rejects_hti_block64_with_mma128(gfx950_params, layout, tile_m, tile_n, n_waves, split_k):
1239:def test_scaled_gemm_uses_current_stream_when_stream_omitted(mode):
1254:def test_scaled_gemm_graph_observes_changed_inputs(mode):
1300:def _tile_corner_args(mma, mode, layout, out_dtype, has_bias, boundary, dm, dn):
1320:def test_scaled_gemm_tile_corners(mma, mode, layout, out_dtype, has_bias, case, boundary, dm, dn):
1336:def _pipeline_corner_args(mma, mode, layout, stages, tiles):
1348:def test_scaled_gemm_pipeline_corners(mma, mode, layout, case, stages, tiles):
1356:def test_scaled_gemm_unequal_partition_corners(mma, mode, layout, out_dtype, has_bias):
1398:def _geometry_corner_args(mma, mode, overrides, sizing, layout, out_dtype, has_bias, split_k):
1414:def _geometry_corner_cases():
1438:def test_scaled_gemm_geometry_corners(args, layout, out_dtype, has_bias, request):
1455:def test_scaled_gemm_swizzle_corners(mode, group_m, grid):
1467:def test_scaled_gemm_corner_configs_are_legal(gfx950_params):
1488:# MXFP8 positive coverage. Scales are logical [outer, K/32], independently
1498:def _mxfp8_cases():
1511:_MX_CASES = tuple(_mxfp8_cases())
1514:def _mxfp8_param(args):
1516:        kernel_kwargs(args), in_dtype_id=SCALED_GEMM_DTYPE_MXFP8,
1526:def _mxfp8_decode(scale):
1534:def _mxfp8_reference(inputs, dtype):
1536:    aq = a.float() * _mxfp8_decode(sa).repeat_interleave(32, dim=1)
1537:    bq = b.float() * _mxfp8_decode(sb).repeat_interleave(32, dim=1).t()
1544:def _mxfp8_scale_view(bits, dtype, storage):
1567:def _mxfp8_inputs(args, seed=7919, *, scale_dtypes=(torch.uint8, torch.uint8),
1580:    sa = _mxfp8_scale_view(sa, scale_dtypes[0], scale_storage[0])
1581:    sb = _mxfp8_scale_view(sb, scale_dtypes[1], scale_storage[1])
1585:def _check_mxfp8_path(args, *, repeats=1, scale_dtypes=(torch.uint8, torch.uint8),
1588:    _mxfp8_param(args)
1592:        inputs = _mxfp8_inputs(args, seed, scale_dtypes=scale_dtypes,
1599:            out, _mxfp8_reference(inputs, args.out_dtype),
1618:def test_mxfp8_path_matrix(args, layout, out_dtype, has_bias, sa_dtype, sb_dtype):
1619:    _check_mxfp8_path(replace(args, layout=layout, out_dtype=out_dtype, has_bias=has_bias),
1626:def test_mxfp8_dense_random_paths(args, layout, out_dtype, has_bias):
1627:    _check_mxfp8_path(replace(args, layout=layout, out_dtype=out_dtype, has_bias=has_bias), dense=True)
1634:def test_mxfp8_tile_corners(args, layout, out_dtype, has_bias, case, boundary, dm, dn):
    assert (
        last_working_k_tiles >= min_k_tiles
    ), f"the final split-K partition requires at least {min_k_tiles} K tiles, got {last_working_k_tiles}"
    if use_half_tile_interleaved:
        assert (
            working_k_tiles >= 2 and working_k_tiles % 2 == 0
        ), f"HTI requires at least two and an even number of K tiles per split-K partition, got {working_k_tiles}"
        assert last_working_k_tiles >= 2 and last_working_k_tiles % 2 == 0, (
            "HTI requires at least two and an even number of K tiles "
            "in the final split-K partition, "
            f"got {last_working_k_tiles}"
        )


def scaled_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    user_kwargs: dict = {},
    stream: Optional[torch.cuda.Stream] = None,
    layout: str = "nt",
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Compute a per-row/per-column FP8 or block-scaled MXFP8 GEMM.

    FP8 uses float32 scales of shapes [M] and [N] (per-row/per-column):
    C = (A @ B) * scale_a[:, None] * scale_b[None, :] [+ bias].
    MXFP8 is selected by ``torch.float8_e8m0fnu`` or raw ``torch.uint8``
    scales of shapes [M, K // 32] and [N, K // 32]. Each E8M0 byte scales
    32 consecutive K elements: C = dequant(A) @ dequant(B) [+ bias].
    Raw scale byte e represents 2**(e - 127); 255 represents NaN.
    Scale shapes are independent of ``layout``; no preshuffling is required.
    Both modes take ``torch.float8_e4m3fn`` data and support the same pipelines.
    MXFP8 HTI with block_k=128 double-buffers scales in four-K-tile chunks,
    overlapping next-chunk prefetch with current-chunk computation. This
    requires no input preshuffle or extra K alignment from the caller.

    Each layout character controls only the corresponding tensor stride:
    N is row-major and T is column-major. Logical tensor shapes never change.
    Inputs that violate the selected layout or DMA alignment are rejected.
    Set ``user_kwargs["split_k"]`` above 1 to atomically reduce K partitions.
    Set ``user_kwargs["k_waves"]`` above 1 for full-tile workgroup-local slice-K.
    Set ``user_kwargs["use_half_tile_interleaved"]`` for the A16W16-style HTI
    pipeline (no slice-K; even K-tile count).
    ``out_dtype`` may be ``torch.bfloat16`` or ``torch.float32``.
    """
    if stream is None:
        stream = torch.cuda.current_stream()
    layout = layout.lower()
    if layout not in ("nn", "nt", "tn", "tt"):
        raise ValueError(f"unsupported GEMM layout: {layout!r}; expected 'nn', 'nt', 'tn', or 'tt'")
    a_is_transposed = layout[0] == "t"
    b_is_transposed = layout[1] == "t"
    device = a.device
    assert a.device == b.device
    assert a.ndim == 2 and b.ndim == 2
    m, k = a.shape
    assert b.shape[0] == k
    n = b.shape[1]
    assert a.dtype == b.dtype
    assert a.dtype == torch.float8_e4m3fn
    if a_is_transposed:
        a_vec_size = GFX950_DMA_BYTES // a.element_size()
        if (
            a.stride(0) != 1
            or a.data_ptr() % GFX950_DMA_BYTES != 0
            or a.stride(1) * a.element_size() % GFX950_DMA_BYTES != 0
            or m % a_vec_size != 0
        ):
            raise ValueError(
                "A does not satisfy the GFX950 DMA requirements for a "
                "column-major input: expected stride(0) == 1, a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride, and M divisible by {a_vec_size}; got "
                f"shape={tuple(a.shape)} and stride={a.stride()}"
            )
    else:
        if (
            a.stride(1) != 1
            or a.data_ptr() % GFX950_DMA_BYTES != 0
            or a.stride(0) * a.element_size() % GFX950_DMA_BYTES != 0
        ):
            raise ValueError(
                "A does not satisfy the GFX950 DMA requirements for a "
                "row-major input: expected stride(1) == 1 and a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride; got shape={tuple(a.shape)} and stride={a.stride()}"
            )
    if b_is_transposed:
        if (
            b.stride(0) != 1
            or b.data_ptr() % GFX950_DMA_BYTES != 0
            or b.stride(1) * b.element_size() % GFX950_DMA_BYTES != 0
        ):
            raise ValueError(
                "B does not satisfy the GFX950 DMA requirements for a "
                "column-major input: expected stride(0) == 1 and a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride; got shape={tuple(b.shape)} and stride={b.stride()}"
            )
    else:
        if (
            b.stride(1) != 1
            or b.data_ptr() % GFX950_DMA_BYTES != 0
            or b.stride(0) * b.element_size() % GFX950_DMA_BYTES != 0
        ):
            raise ValueError(
                "B does not satisfy the GFX950 DMA requirements for a "
                "row-major input: expected stride(1) == 1 and a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride; got shape={tuple(b.shape)} and stride={b.stride()}"
            )
    mx_scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)
    is_mxfp8 = scale_a.dtype in mx_scale_dtypes or scale_b.dtype in mx_scale_dtypes
    assert scale_a.device == device and scale_b.device == device
    if is_mxfp8:
        if scale_a.dtype not in mx_scale_dtypes or scale_b.dtype not in mx_scale_dtypes:
            raise ValueError("MXFP8 requires both scales to have E8M0 or uint8 dtype")
        if k % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"MXFP8 requires K divisible by {MXFP8_BLOCK_SIZE}")
        if tuple(scale_a.shape) != (m, k // MXFP8_BLOCK_SIZE):
            raise ValueError("MXFP8 scale_a must have shape [M, K // 32]")
        if tuple(scale_b.shape) != (n, k // MXFP8_BLOCK_SIZE):
            raise ValueError("MXFP8 scale_b must have shape [N, K // 32]")
        # Preserve E8M0 encodings, not a numeric conversion to integers.
        # Materialize on the launch stream so strided scale inputs are safe.
        with torch.cuda.stream(stream):
            scale_a = scale_a.view(torch.uint8).contiguous()
            scale_b = scale_b.view(torch.uint8).contiguous()
            # contiguous() is a no-op on an offset contiguous view. Dword
            # direct-to-LDS requires 4-byte alignment, including leading stride.
            if user_kwargs.get("block_k", 128) % 128 == 0:
                if scale_a.data_ptr() % 4 != 0 or scale_a.stride(0) % 4 != 0:
                    scale_a = scale_a.clone(memory_format=torch.contiguous_format)
                if scale_b.data_ptr() % 4 != 0 or scale_b.stride(0) % 4 != 0:
                    scale_b = scale_b.clone(memory_format=torch.contiguous_format)
    else:
        assert scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32
        assert scale_a.ndim == 1 and scale_a.shape[0] == m
        assert scale_b.ndim == 1 and scale_b.shape[0] == n
        if not scale_a.is_contiguous():
            scale_a = scale_a.contiguous()
        if not scale_b.is_contiguous():
            scale_b = scale_b.contiguous()
    if out_dtype is None:
        out_dtype = torch.bfloat16 if out is None else out.dtype
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported output dtype {out_dtype}; expected torch.bfloat16 or torch.float32")
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    else:
        assert out.dtype == out_dtype
        assert out.device == device
        assert out.is_contiguous()
    out = out.view(-1, n)
    assert out.shape[0] == m
    assert out.dtype == out_dtype

    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    kwargs = {
        "block_m": 256,
        "block_n": 256,
        "block_k": 128,
        "stages": 2,
        "split_k": 1,
        "m_waves": 2,
        "n_waves": 4,
        "k_waves": 1,
        "group_m": 0,
        "use_half_tile_interleaved": True,
    }

    kwargs.update(user_kwargs)
    kwargs["a_is_transposed"] = a_is_transposed
    kwargs["b_is_transposed"] = b_is_transposed
    kwargs["in_dtype_id"] = SCALED_GEMM_DTYPE_MXFP8 if is_mxfp8 else SCALED_GEMM_DTYPE_FP8
    kwargs["out_dtype_id"] = SCALED_GEMM_DTYPE_FP32 if out.dtype is torch.float32 else SCALED_GEMM_DTYPE_BF16
    kwargs["has_bias"] = False if bias is None else True
    split_k = kwargs["split_k"]
    assert_no_k_tail(k, kwargs)

    if bias is not None:
        assert bias.shape[0] == n
        assert bias.dtype == out_dtype

    param = make_scaled_gemm_param_and_validate(m, n, k, kwargs)
    assert param is not None, "unsupported scaled_gemm_gfx950 shape/config"
    a_arg = _dynamic_tensor_arg(a, 0 if a_is_transposed else 1)
    b_arg = _dynamic_tensor_arg(b, 0 if b_is_transposed else 1)
    out_arg = _dynamic_tensor_arg(out, 1)
    scale_a_arg = _dynamic_tensor_arg(scale_a, 1 if is_mxfp8 else 0)
    scale_b_arg = _dynamic_tensor_arg(scale_b, 1 if is_mxfp8 else 0)
    bias_arg = scale_a_arg if bias is None else _dynamic_tensor_arg(bias, 0)
    semaphore, signal = get_split_k_buffers(stream, device) if param.is_split_k else (scale_a_arg, scale_a_arg)
    dispatch_args = (
        out_arg,
        a_arg,
        b_arg,
        scale_a_arg,
        scale_b_arg,
        bias_arg,
        semaphore,
        signal,
        split_k,
        param,
        stream,
    )
    run_cached(
        scaled_gemm_gfx950,
        *dispatch_args,
        constexpr_param=param,
        compiler=flyc.compile,
        dispatch_args=dispatch_args,
    )
    return out
    "1x128 and 128x128 scaling not available with ROCm"
  );
#endif
}

Tensor&
_scaled_mxfp8_mxfp8(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const SwizzleType swizzle_a,
          const Tensor& scale_b, const SwizzleType swizzle_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          Tensor& out) {
  // Restrictions:
  // A, B are FP8, scales are e8m0, A: shape K//32, B: K, N//32
  // Scales must be swizzled
  TORCH_CHECK_VALUE(isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()), "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(), mat_b.scalar_type());

#ifdef USE_ROCM
  auto scale_a_elems = ceil_div<int64_t>(mat_a.size(0), 32) * mat_a.size(1);
  auto scale_b_elems = ceil_div<int64_t>(mat_b.size(1), 32) * mat_b.size(0);
#else
  auto scale_a_elems = round_up<int64_t>(mat_a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_a.size(1), 32), 4);
  auto scale_b_elems = round_up<int64_t>(mat_b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_b.size(0), 32), 4);
#endif
  TORCH_CHECK_VALUE(scale_a_elems == scale_a.numel(),
         "For Blockwise scaling scale_a should have ", scale_a_elems, " elements, got: ", scale_a.numel());
  TORCH_CHECK_VALUE(scale_b_elems == scale_b.numel(),
         "For Blockwise scaling scale_b should have ", scale_b_elems, " elements, got: ", scale_b.numel());

#ifndef USE_ROCM
  TORCH_CHECK_VALUE(swizzle_a == SwizzleType::SWIZZLE_32_4_4, "scale_a must be swizzled to SWIZZLE_32_4_4 format");
  TORCH_CHECK_VALUE(swizzle_b == SwizzleType::SWIZZLE_32_4_4, "scale_b must be swizzled to SWIZZLE_32_4_4 format");
#endif

  TORCH_CHECK_VALUE(scale_a.is_contiguous() && scale_b.is_contiguous(),
        "For Blockwise scaling both scales should be contiguous");

  TORCH_CHECK_VALUE(out.scalar_type() == out_dtype, "expected out.scalar_type() to be ", out_dtype, ", but got ", out_dtype);

  auto scaling_choice_a = ScalingType::BlockWise1x32;
  auto scaling_choice_b = ScalingType::BlockWise1x32;

#ifdef USE_ROCM
#if ROCM_VERSION >= 70000
  check_blockwise_e8m0fnu_arch_supported();

  TORCH_CHECK_VALUE(mat_a.size(0) % 32 == 0 && mat_a.size(1) % 32 == 0 &&
              mat_b.size(0) % 32 == 0 && mat_b.size(1) % 32 == 0,
              "Matrix dimensions must be multiples of 32 for block-wise scaling");

  TORCH_CHECK_VALUE(out.scalar_type() == ScalarType::BFloat16 ||
              out.scalar_type() == ScalarType::Half,
              "Block-wise scaling only supports BFloat16 or Half output types");
  return _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, bias, false /* use_fast_accum */, out);
#else
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Block-wise scaling for Float8_e8m0fnu requires ROCm 7.0 or later");
#endif
#else
  return _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, bias, false /* use_fast_accum */, out);
#endif
}

void
_check_mxfp4_support() {
#ifndef USE_ROCM
  auto dprops = at::cuda::getCurrentDeviceProperties();
  // Only on B200 GPUs
  TORCH_CHECK_NOT_IMPLEMENTED(
    // B200 = 10.0, B300 = 10.3
    dprops->major == 10,
    "MXFP4 scaling only supported in CUDA for B200/B300"
  );
#endif
}


Tensor&
_scaled_mxfp4_mxfp4(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const SwizzleType swizzle_a,
          const Tensor& scale_b, const SwizzleType swizzle_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          Tensor& out) {
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_bf6.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_bf8.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_common.hpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp4.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp4_bpreshuffle.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp6.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp8.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp8_bf8.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp8_bpreshuffle.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp8_v1.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/moe_gemm1_xdl_mx_fp4.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/moe_gemm1_xdl_mx_fp4_bns.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/moe_gemm1_xdl_mx_fp4_bpreshuffle.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/moe_gemm2_xdl_mx_fp4.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/moe_gemm2_xdl_mx_fp4_bns.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/moe_gemm2_xdl_mx_fp4_bpreshuffle.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/mx_flatmm.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/mx_flatmm.hpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/mx_flatmm_arch_traits.hpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/mx_flatmm_data_cache_prefetch.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/mx_flatmm_instance.cmake
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/mx_flatmm_instance.cpp.in
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/mx_flatmm_instance.hpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/mxgemm/run_mx_flatmm.inc
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/18_flatmm/script/smoke_test_mx.sh
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/38_block_scale_gemm/gemm_bquant_quantgrouped_mx_bf16bf16.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/38_block_scale_gemm/gemm_bquant_quantgrouped_mx_bf16bf8.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/38_block_scale_gemm/gemm_bquant_quantgrouped_mx_bf16fp4.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/42_mx_gemm
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/42_mx_gemm/mx_gemm.cpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/42_mx_gemm/mx_gemm.hpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/42_mx_gemm/mx_gemm_instance.hpp
/home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/42_mx_gemm/run_mx_gemm.inc
/home/yuxu/PeakGemm/.clang-format
/home/yuxu/PeakGemm/.git/FETCH_HEAD
/home/yuxu/PeakGemm/.git/HEAD
/home/yuxu/PeakGemm/.git/ORIG_HEAD
/home/yuxu/PeakGemm/.git/config
/home/yuxu/PeakGemm/.git/description
/home/yuxu/PeakGemm/.git/hooks/applypatch-msg.sample
/home/yuxu/PeakGemm/.git/hooks/commit-msg.sample
/home/yuxu/PeakGemm/.git/hooks/fsmonitor-watchman.sample
/home/yuxu/PeakGemm/.git/hooks/post-update.sample
/home/yuxu/PeakGemm/.git/hooks/pre-applypatch.sample
/home/yuxu/PeakGemm/.git/hooks/pre-commit.sample
/home/yuxu/PeakGemm/.git/hooks/pre-merge-commit.sample
/home/yuxu/PeakGemm/.git/hooks/pre-push.sample
/home/yuxu/PeakGemm/.git/hooks/pre-rebase.sample
/home/yuxu/PeakGemm/.git/hooks/pre-receive.sample
/home/yuxu/PeakGemm/.git/hooks/prepare-commit-msg.sample
/home/yuxu/PeakGemm/.git/hooks/push-to-checkout.sample
/home/yuxu/PeakGemm/.git/hooks/sendemail-validate.sample
/home/yuxu/PeakGemm/.git/hooks/update.sample
/home/yuxu/PeakGemm/.git/index
/home/yuxu/PeakGemm/.git/info/exclude
/home/yuxu/PeakGemm/.git/logs/HEAD
/home/yuxu/PeakGemm/.git/packed-refs
/home/yuxu/PeakGemm/.gitignore
/home/yuxu/PeakGemm/LICENSE
/home/yuxu/PeakGemm/PeakGemm/__init__.py
/home/yuxu/PeakGemm/PeakGemm/hgemm_sm80_jit.py
/home/yuxu/PeakGemm/README.md
/home/yuxu/PeakGemm/a.out
mi355x 200 18745
it Precision Matrix (MXFP6) Performance 10.1 PFLOPs Peak Microscaling Eight-bit Precision Matrix (MXFP8) Performance 5 PFLOPs Peak Open Compute Project Eight-bit Precision Matrix (OCP-FP8) Performance (E5M2, E4M3) 5 PFLOPs Peak Open Compute Project Eight-bit Precision Matrix (OCP-FP8) Performance with Structured Sparsity (E5M2, E4M3) 10.1 PFLOPs Peak Half Precision Matrix (FP16) Performance 2.5 PF
ision Matrix (MXFP8) Performance 5 PFLOPs Peak Open Compute Project Eight-bit Precision Matrix (OCP-FP8) Performance (E5M2, E4M3) 5 PFLOPs Peak Open Compute Project Eight-bit Precision Matrix (OCP-FP8) Performance with Structured Sparsity (E5M2, E4M3) 10.1 PFLOPs Peak Half Precision Matrix (FP16) Performance 2.5 PFLOPs Peak Half Precision Matrix (FP16) Performance with Structured Sparsity 5 PFLOPs
CP-FP8) Performance (E5M2, E4M3) 5 PFLOPs Peak Open Compute Project Eight-bit Precision Matrix (OCP-FP8) Performance with Structured Sparsity (E5M2, E4M3) 10.1 PFLOPs Peak Half Precision Matrix (FP16) Performance 2.5 PFLOPs Peak Half Precision Matrix (FP16) Performance with Structured Sparsity 5 PFLOPs Peak Half Precision (FP16) Performance 157.3 TFLOPs Peak Single Precision Matrix (FP32) Performa
ing high density infrastructures with 288GB HBM3E memory, 8TB/s bandwidth, and expanded MXFP6 and MXFP4 datatype support. View MI355X Brochure View MI355X Platform Brochure AMD Instinct Cloud Options AMD Instinct Solutions Collapse All Expand All Product Basics Name AMD Instinctâ¢ MI355X Family Instinct Series Instinct MI350 Series Form Factor Servers Launch Date 6/12/2025 GPU Specifications GPU 
es 1024 Compute Units 256 Peak Engine Clock 2400 MHz Peak Microscaling Four-bit Precision Matrix (MXFP4) Performance 10.1 PFLOPs Peak Microscaling Six-bit Precision Matrix (MXFP6) Performance 10.1 PFLOPs Peak Microscaling Eight-bit Precision Matrix (MXFP8) Performance 5 PFLOPs Peak Open Compute Project Eight-bit Precision Matrix (OCP-FP8) Performance (E5M2, E4M3) 5 PFLOPs Peak Open Compute Project
 AMD Instinctâ¢ MI350X / MI355X GPUs, when comparing FP64, FP32, FP16, OCP-FP8, FP8, MXFP6, FP6, MXFP4, FP4, INT8, and bfloat16 datatypes with Vector, Matrix, or Tensor with Sparsity as applicable, vs. NVIDIA Blackwell B200 accelerator. Server manufacturers may vary configurations, yielding different results. MI350-009A Based on calculations by AMD Performance Labs in May 2025, to determine the p
rmance enabling high density infrastructures with 288GB HBM3E memory, 8TB/s bandwidth, and expanded MXFP6 and MXFP4 datatype support. View MI355X Brochure View MI355X Platform Brochure AMD Instinct Cloud Options AMD Instinct Solutions Collapse All Expand All Product Basics Name AMD Instinctâ¢ MI355X Family Instinct Series Instinct MI350 Series Form Factor Servers Launch Date 6/12/2025 GPU Specifi
bling high density infrastructures with 288GB HBM3E memory, 8TB/s bandwidth, and expanded MXFP6 and MXFP4 datatype support. View MI355X Brochure View MI355X Platform Brochure AMD Instinct Cloud Options AMD Instinct Solutions Collapse All Expand All Product Basics Name AMD Instinctâ¢ MI355X Family Instinct Series Instinct MI350 Series Form Factor Servers Launch Date 6/12/2025 GPU Specifications GP
ores 1024 Compute Units 256 Peak Engine Clock 2400 MHz Peak Microscaling Four-bit Precision Matrix (MXFP4) Performance 10.1 PFLOPs Peak Microscaling Six-bit Precision Matrix (MXFP6) Performance 10.1 PFLOPs Peak Microscaling Eight-bit Precision Matrix (MXFP8) Performance 5 PFLOPs Peak Open Compute Project Eight-bit Precision Matrix (OCP-FP8) Performance (E5M2, E4M3) 5 PFLOPs Peak Open Compute Proje
x (FP16) Performance with Structured Sparsity 5 PFLOPs Peak Half Precision (FP16) Performance 157.3 TFLOPs Peak Single Precision Matrix (FP32) Performance 157.3 TFLOPs Peak Single Precision (FP32) Performance 157.3 TFLOPs Peak Double Precision Matrix (FP64) Performance 78.6 TFLOPs Peak Double Precision (FP64) Performance 78.6 TFLOPs Peak INT8 Matrix Performance 5 POPs Peak INT8 Matrix Performance 
alf Precision (FP16) Performance 157.3 TFLOPs Peak Single Precision Matrix (FP32) Performance 157.3 TFLOPs Peak Single Precision (FP32) Performance 157.3 TFLOPs Peak Double Precision Matrix (FP64) Performance 78.6 TFLOPs Peak Double Precision (FP64) Performance 78.6 TFLOPs Peak INT8 Matrix Performance 5 POPs Peak INT8 Matrix Performance with Structured Sparsity 10.1 POPs Peak bfloat16 (BF16) Matri
gle Precision Matrix (FP32) Performance 157.3 TFLOPs Peak Single Precision (FP32) Performance 157.3 TFLOPs Peak Double Precision Matrix (FP64) Performance 78.6 TFLOPs Peak Double Precision (FP64) Performance 78.6 TFLOPs Peak INT8 Matrix Performance 5 POPs Peak INT8 Matrix Performance with Structured Sparsity 10.1 POPs Peak bfloat16 (BF16) Matrix Performance 2.5 PFLOPs Peak bfloat16 (BF16) Matrix P
cdna4 404 679
flydsl_examples 403 281
stderr:
[empty]<\observation|>

<|thought|>AMD 官方网页确认 MI355X 的稠密 MXFP8 峰值为约 5 PFLOPS（不是 MXFP4/稀疏的 10.1 PFLOPS）。下一步并行准备公平基准和 CK 原生 microscaling 实例，先拿到 M0 正确性与 ASM/trace，再决定优化。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
mkdir -p mxfp8_8192/kernels
cp /home/yuxu/flydsl-examples/kernels/{__init__,common,gemm_a16w16_gfx950,gemm_a16w16_gfx950_utils,scaled_gemm_gfx950}.py mxfp8_8192/kernels/
cp mxfp8_8192/kernels/scaled_gemm_gfx950.py mxfp8_8192/artifacts/baseline-source.py
cp /home/yuxu/flydsl-examples/LICENSE mxfp8_8192/sources/FlyDSL-examples-LICENSE 2>/dev/null || true
cat /home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp8.cpp
head -180 /home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_common.hpp
cat /home/yuxu/aiter/3rdparty/composable_kernel/example/ck_tile/42_mx_gemm/mx_gemm_instance.hpp | head -160
grep -nE 'BlockWise1x32|e8m0|scale_a' /home/yuxu/pytorch/aten/src/ATen/native/hip/ScaledBlas.cpp | head -70
grep -R -nE 'hipblasLt.*[Ss]cale|VEC32|E8M0' /home/yuxu/pytorch/aten/src/ATen/hip/HIPBlas.cpp | head -30
python - <<'PY'
import torch
print(torch.ops.aten._scaled_mm.out._schema)
a=torch.randn(256,256,device='cuda').to(torch.float8_e4m3fn)
b=torch.randn(256,256,device='cuda').to(torch.float8_e4m3fn)
s=torch.full((256,8),127,device='cuda',dtype=torch.uint8).view(torch.float8_e8m0fnu)
try:
    c=torch._scaled_mm(a,b.T,scale_a=s,scale_b=s,out_dtype=torch.bfloat16)
    print('Torch MXFP8 OK',c.shape, (c.float()-a.float()@b.float().T).abs().max().item())
except Exception as e: print('Torch MXFP8 error:',e)
PY
cat /sys/class/kfd/kfd/topology/nodes/2/properties | head -50
grep -n 'FLYDSL.*CACHE\|FLYDSL.*DUMP' /opt/venv/lib/python3.12/site-packages/flydsl/compiler/*.py /opt/venv/lib/python3.12/site-packages/flydsl/runtime/*.py
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gemm_mx_common.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_gemm_xdl_cshuffle_v3_mx.hpp"

using ADataType = ck::f8_t;
using BDataType = ck::f8_t;

using XDataType = ck::e8m0_bexp_t;

using CDataType        = ck::half_t;
using AccDataType      = float;
using CShuffleDataType = CDataType;

using ALayout = Row;
using BLayout = Col;
using CLayout = Row;

using AElementOp = PassThrough; // elementwise transformation for A matrix
using BElementOp = PassThrough; // elementwise transformation for B matrix
using CElementOp = PassThrough; // elementwise transformation for C matrix

constexpr ck::index_t ScaleBlockSize = 32; // scaling block size
constexpr ck::index_t KPerBlock      = 256;

constexpr auto GemmSpec      = ck::tensor_operation::device::GemmSpecialization::Default;
constexpr auto BlkGemmPSched = ck::BlockGemmPipelineScheduler::Intrawave;
constexpr auto BlkGemmPVer   = ck::BlockGemmPipelineVersion::v3;

using DeviceOpInstance = ck::tensor_operation::device::DeviceGemmMX_Xdl_CShuffleV3<
    ALayout,          // ALayout
    BLayout,          // BLayout
    CLayout,          // CLayout
    ADataType,        // ADataType
    XDataType,        // AScaleDataType
    BDataType,        // BDataType
    XDataType,        // BScaleDataType
    CDataType,        // CDataType
    AccDataType,      // GemmAccDataType
    CShuffleDataType, // CShuffleDataType
    AElementOp,       // AElementwiseOperation
    BElementOp,       // BElementwiseOperation
    CElementOp,       // CElementwiseOperation
    GemmSpec,         // GemmSpec
    ScaleBlockSize,   // ScaleBlockSize: Scaling block size
    256,              // BlockSize: Thread block size
    128,              // MPerBlock
    128,              // NPerBlock
    KPerBlock,        // KPerBlock
    16,               // AK1
    16,               // BK1
    16,               // MPerXDL
    16,               // NPerXDL
    4,                // MXdlPerWave
    4,                // NXdlPerWave
    S<16, 16, 1>,     // ABlockTransferThreadClusterLengths_AK0_M_AK1
    S<1, 0, 2>,       // ABlockTransferThreadClusterArrangeOrder
    S<1, 0, 2>,       // ABlockTransferSrcAccessOrder
    2,                // ABlockTransferSrcVectorDim
    16,               // ABlockTransferSrcScalarPerVector
    16,               // ABlockTransferDstScalarPerVector_AK1
    true,             // ABlockLdsExtraM
    S<16, 16, 1>,     // BBlockTransferThreadClusterLengths_BK0_N_BK1
    S<1, 0, 2>,       // BBlockTransferThreadClusterArrangeOrder
    S<1, 0, 2>,       // BBlockTransferSrcAccessOrder
    2,                // BBlockTransferSrcVectorDim
    16,               // BBlockTransferSrcScalarPerVector
    16,               // BBlockTransferDstScalarPerVector_BK1
    true,             // BBlockLdsExtraN
    2,                // CShuffleMXdlPerWavePerShuffle
    2,                // CShuffleNXdlPerWavePerShuffle
    S<1, 32, 1, 8>,   // CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock
    8,                // CShuffleBlockTransferScalarPerVector_NPerBlock
    BlkGemmPSched,    // BlkGemmPipeSched
    BlkGemmPVer,      // BlkGemmPipelineVer
    ADataType,        // ComputeTypeA
    BDataType         // ComputeTypeB
    >;

int main(int argc, char* argv[])
{
    return run_mx_gemm_example<DeviceOpInstance,
                               ADataType,
                               BDataType,
                               XDataType,
                               XDataType,
                               CDataType,
                               ALayout,
                               BLayout,
                               CLayout,
                               AElementOp,
                               BElementOp,
                               CElementOp,
                               AccDataType,
                               CShuffleDataType,
                               ScaleBlockSize>(argc, argv)
               ? 0
               : -1;
}
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <iostream>

#include "ck/ck.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/element/unary_element_wise_operation.hpp"
#include "ck/tensor_operation/gpu/device/gemm_specialization.hpp"
#include "ck/library/utility/host_tensor_generator.hpp"
#include "ck/utility/blkgemmpipe_scheduler.hpp"
#include "ck/utility/data_type.hpp"
#include "ck/utility/sequence.hpp"
#include "ck/library/reference_tensor_operation/cpu/reference_mx_gemm.hpp"
#include "ck/library/utility/check_err.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/library/utility/fill.hpp"
#include "ck/library/utility/host_tensor.hpp"

using ::ck::DeviceMem;
using ::ck::HostTensorDescriptor;
using ::ck::Tensor;

template <ck::index_t... Is>
using S = ck::Sequence<Is...>;

using Row    = ck::tensor_layout::gemm::RowMajor;
using Col    = ck::tensor_layout::gemm::ColumnMajor;
using MFMA   = ck::tensor_layout::gemm::MFMA;
using Bypass = ck::tensor_layout::BypassLayoutVerification;

using PassThrough = ck::tensor_operation::element_wise::PassThrough;

using ck::type_convert;

struct ExecutionConfig final
{
    int do_verification = 1;     // (0=no, 1=CPU)
    int init_method     = 2;     // (0=constant values, 1=integer values, 2=decimal values)
    bool time_kernel    = false; // (0=no, 1=yes)
    int verbosity       = 0;     // (0=no info, 1=verbose info)
    int warm_up         = 10;
    int repeat          = 10;
};

struct ProblemSizeSplitK final
{

    ck::index_t M = 3840;
    ck::index_t N = 4096;
    ck::index_t K = 4096;

    ck::index_t StrideA = -1;
    ck::index_t StrideB = -1;
    ck::index_t StrideC = -1;

    ck::index_t KBatch = 1;
};

bool parse_cmd_args(int argc,
                    char* argv[],
                    ProblemSizeSplitK& problem_size,
                    ExecutionConfig& config)
{
    if(argc == 1)
    {
        // use default case
    }
    else if(argc == 5)
    {
        config.do_verification = std::stoi(argv[1]);
        config.init_method     = std::stoi(argv[2]);
        config.time_kernel     = std::stoi(argv[3]);
        config.verbosity       = std::stoi(argv[4]);
    }
    else if(argc >= 11)
    {
        config.do_verification = std::stoi(argv[1]);
        config.init_method     = std::stoi(argv[2]);
        config.time_kernel     = std::stoi(argv[3]);
        config.verbosity       = std::stoi(argv[4]);

        problem_size.M = std::stoi(argv[5]);
        problem_size.N = std::stoi(argv[6]);
        problem_size.K = std::stoi(argv[7]);

        problem_size.StrideA = std::stoi(argv[8]);
        problem_size.StrideB = std::stoi(argv[9]);
        problem_size.StrideC = std::stoi(argv[10]);

        if(argc >= 12)
        {
            problem_size.KBatch = std::stoi(argv[11]);
            config.warm_up      = std::stoi(argv[12]);
            config.repeat       = std::stoi(argv[13]);
        }
    }
    else
    {
        std::cerr << "arg1: verification (0=no, 1=CPU)" << std::endl
                  << "arg2: initialization (0=constant values, 1=integer values, 2=decimal values)"
                  << std::endl
                  << "arg3: time kernel (0=no, 1=yes)" << std::endl
                  << "arg4: verbosity (0=no info, 1=verbose info)" << std::endl
                  << "arg5 to 10: M(256x), N(256x), K(512x), StrideA, StrideB, StrideC" << std::endl
                  << "arg11: KBatch" << std::endl
                  << "arg12: warmup runs pre-timing" << std::endl
                  << "arg13: repeat run count for timing" << std::endl;

        return false;
    }

    return true;
}

template <bool KLast>
void preShuffleScaleBuffer_gfx950(ck::e8m0_bexp_t* src, ck::e8m0_bexp_t* dst, int MN, int K)
{
    int MNXdlPack = 2;
    int KXdlPack  = 2;

    int XdlMNThread = 16;
    int XdlKThread  = 64 / XdlMNThread;

    int K0 = K / KXdlPack / XdlKThread; // KRepeat

    // On gfx950, WarpSize=64:
    // The 4 16x128 building blocks will be packed into 1 32x256
    // The 8 16x16x128 mfma will be packed into 1 32x32x256

    // unfold the MN32xK(256/32) scale buffer
    //    4            16             2           2
    // To XdlKThread-> XdlMNThread -> KXdlPack -> MNXdlPack
    // Then, MNRepeat->KRepeat

    for(int n = 0; n < MN; ++n)
    {
        for(int k = 0; k < K; ++k)
        {
            int n0    = n / (XdlMNThread * MNXdlPack); // i MNRepeat
            int tempn = n % (XdlMNThread * MNXdlPack);
            int n1    = tempn % XdlMNThread; // i XdlMNThread
            int n2    = tempn / XdlMNThread; // i MNXdlPack

            int k0    = k / (XdlKThread * KXdlPack); // i KRepeat
            int tempk = k % (XdlKThread * KXdlPack);
            int k1    = tempk % XdlKThread; // i XdlKThread
            int k2    = tempk / XdlKThread; // i KXdlPack

            int outputIndex = n0 * MNXdlPack * KXdlPack * XdlMNThread * XdlKThread * K0 +
                              k0 * MNXdlPack * KXdlPack * XdlMNThread * XdlKThread +
                              k1 * MNXdlPack * KXdlPack * XdlMNThread + n1 * MNXdlPack * KXdlPack +
                              k2 * MNXdlPack + n2;
            // src[n * K + k] = ck::type_convert<ck::e8m0_bexp_t>(static_cast<float>(powf(2.0f,
            // 2-k)));

            if constexpr(KLast)
                dst[outputIndex] = src[n * K + k];
            else
                dst[outputIndex] = src[k * MN + n];
        }
    }
}

/**
 * Pre-shuffle scale buffer for gfx1250 16x16x128 wmma scale instruction
 *
 * @tparam ScaleType Scale data type
 * @tparam KStride Whether K is the leading dimension of the scale buffer
 */
template <typename ScaleType, ck::index_t ScaleBlockSize, bool KStride>
void preShuffleScaleBuffer_gfx1250(const ScaleType* src,
                                   ScaleType* dst,
                                   ck::index_t MN,
                                   ck::index_t K)
{

    static_assert(ScaleBlockSize == 32 && sizeof(ScaleType) == 1,
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/host.hpp"
#include "mx_gemm.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_async.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_async_eight_waves.hpp"
#include "ck_tile/ops/gemm/pipeline/wp_mx_pipeline_agmem_bgmem_creg_v1.hpp"

template <typename Layout>
using is_row_major_t = ck_tile::bool_constant<
    std::is_same_v<ck_tile::remove_cvref_t<Layout>, ck_tile::tensor_layout::gemm::RowMajor>>;

template <typename GemmConfig,
          typename ADataType,
          typename BDataType,
          typename AScaleDataType,
          typename BScaleDataType,
          typename AccDataType,
          typename CDataType,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          bool persistent,
          bool Splitk>
float mx_gemm_calc(const ck_tile::MxGemmHostArgs<1, 1, 0>& args, const ck_tile::stream_config& s)
{
    using GemmShape = ck_tile::TileGemmShape<
        ck_tile::sequence<GemmConfig::M_Tile, GemmConfig::N_Tile, GemmConfig::K_Tile>,
        ck_tile::sequence<GemmConfig::M_Warp, GemmConfig::N_Warp, GemmConfig::K_Warp>,
        ck_tile::
            sequence<GemmConfig::M_Warp_Tile, GemmConfig::N_Warp_Tile, GemmConfig::K_Warp_Tile>>;

    using MXGemmTraits = ck_tile::TileGemmUniversalTraits<GemmConfig::kPadM,
                                                          GemmConfig::kPadN,
                                                          GemmConfig::kPadK,
                                                          GemmConfig::DoubleSmemBuffer,
                                                          ALayout,
                                                          BLayout,
                                                          CLayout,
                                                          GemmConfig::TransposeC,
                                                          GemmConfig::UseStructuredSparsity,
                                                          persistent,
                                                          GemmConfig::NumWaveGroups,
                                                          GemmConfig::Preshuffle>;

    using ComputeDataType = ADataType;
    static_assert(sizeof(ComputeDataType) >= sizeof(BDataType),
                  "mixed_prec_gemm requires ADataType is a wider type than BDataType");

    using AComputeDataType = ADataType;
    using BComputeDataType = BDataType;

    using MXPipelineProblem = ck_tile::MxGemmPipelineProblem<ADataType,
                                                             BDataType,
                                                             AccDataType,
                                                             GemmShape,
                                                             MXGemmTraits,
                                                             GemmConfig::Scheduler,
                                                             ck_tile::element_wise::PassThrough,
                                                             ck_tile::element_wise::PassThrough,
                                                             AComputeDataType,
                                                             BComputeDataType,
                                                             AScaleDataType,
                                                             BScaleDataType>;

    constexpr bool IsEightWave =
        (GemmConfig::M_Warp * GemmConfig::N_Warp * GemmConfig::K_Warp) == 8;
    using MXGemmPipeline = std::conditional_t<
        GemmConfig::Preshuffle,
        ck_tile::MXGemmPreshufflePipelineAGmemBGmemCRegV1<MXPipelineProblem>,
        std::conditional_t<IsEightWave,
                           ck_tile::GemmPipelineAgBgCrCompAsyncEightWaves<MXPipelineProblem>,
                           ck_tile::GemmPipelineAgBgCrCompAsync<MXPipelineProblem>>>;

    using TilePartitioner =
        ck_tile::GemmSpatiallyLocalTilePartitioner<GemmShape,
                                                   GemmConfig::TileParitionerGroupNum,
                                                   GemmConfig::TileParitionerM01>;

    constexpr ck_tile::index_t BlockedXDLNPerWarp = GemmConfig::Preshuffle ? 2 : 1;

    using GemmEpilogue =
        std::conditional_t<GemmConfig::TiledMMAPermuteN,
                           ck_tile::PermuteNEpilogue<
                               ck_tile::PermuteNEpilogueProblem<ComputeDataType,
                                                                ComputeDataType,
                                                                ck_tile::tuple<>, // DsDataType
                                                                AccDataType,
                                                                CDataType,
                                                                ck_tile::tuple<>, // DsLayout
                                                                CLayout,
                                                                ck_tile::element_wise::PassThrough,
                                                                TilePartitioner::MPerBlock,
                                                                TilePartitioner::NPerBlock,
                                                                GemmConfig::M_Warp,
                                                                GemmConfig::N_Warp,
                                                                GemmConfig::M_Warp_Tile,
                                                                GemmConfig::N_Warp_Tile,
                                                                GemmConfig::K_Warp_Tile,
                                                                MXPipelineProblem::TransposeC,
                                                                false, // FixedVectorSize_ (Default)
                                                                1>>,   // VectorSizeC_ (Default)
                           ck_tile::CShuffleEpilogue<ck_tile::CShuffleEpilogueProblem<
                               ComputeDataType,
                               ComputeDataType,
                               ck_tile::tuple<>, // DsDataType
                               AccDataType,
                               CDataType,
                               ck_tile::tuple<>, // DsLayout
                               CLayout,
                               ck_tile::element_wise::PassThrough,
                               TilePartitioner::MPerBlock,
                               TilePartitioner::NPerBlock,
                               GemmConfig::M_Warp,
                               GemmConfig::N_Warp,
                               GemmConfig::M_Warp_Tile,
                               GemmConfig::N_Warp_Tile,
                               GemmConfig::K_Warp_Tile,
                               MXPipelineProblem::TransposeC,
                               GemmConfig::NumWaveGroups,
                               false, // FixedVectorSize_ (Default)
                               1,     // VectorSizeC_ (Default)
                               BlockedXDLNPerWarp,
                               false,                      // DoubleSmemBuffer_ (Default)
                               ComputeDataType,            // AComputeDataType
                               ComputeDataType,            // BComputeDataType
                               !GemmConfig::Preshuffle>>>; // TilesPacked_ (because of
                                                           // packed scales)

    using Kernel = ck_tile::MxGemmKernel<TilePartitioner, MXGemmPipeline, GemmEpilogue>;

    auto kargs = Kernel::MakeKernelArgs(args);

    if(!Kernel::IsSupportedArgument(kargs))
    {
        throw std::runtime_error(
            "MX GEMM: unsupported shape/configuration (set CK_TILE_LOGGING=1 for details).");
    }

    constexpr int kBlockPerCu = 1;

    const auto kernel = ck_tile::make_kernel<kBlockPerCu>(
        Kernel{}, Kernel::GridSize(args.M, args.N, args.k_batch), Kernel::BlockSize(), 0, kargs);

    // For split-K (k_batch > 1) the kernel's epilogue uses atomic_add into C, so C must be
    // zeroed before every kernel launch -- not just once before the first warmup iteration.
    // Mirror universal_gemm's preprocess pattern.
    auto clear_gemm_output = [&]() {
        if(args.k_batch > 1)
        {
            (void)hipMemsetAsync(args.e_ptr, 0, args.M * args.N * sizeof(CDataType), s.stream_id_);
        }
    };

    return ck_tile::launch_kernel_time_mask(s, clear_gemm_output, kernel);
}
83:static void check_blockwise_e8m0fnu_arch_supported() {
90:      "Block-wise scaling for Float8_e8m0fnu is only supported on ",
101: * - If scale tensor is `Float8_e8m0fnu` or `Float8_e4m3fn`:
153:// 1x32 blocks for microscaled fp8 data and fp8_e8m0fnu scales
157:  bool is_fp8_path = (isFloat8Type(t.scalar_type()) && scale.scalar_type() == at::kFloat8_e8m0fnu
161:  is_packed_fp4_path = (t.scalar_type() == ScalarType::Float4_e2m1fn_x2 && scale.scalar_type() == at::kFloat8_e8m0fnu
196:    case ScalingType::BlockWise1x32:
210:    const at::Tensor& scale_a, const at::Tensor& scale_b) {
214:    bool use_swizzled_scale = (rhs == ScalingType::BlockWise1x16 || rhs == ScalingType::BlockWise1x32);
217:    if (is_desired_scaling(a, scale_a, lhs) && is_desired_scaling(b.t(), scale_b_check, rhs)) {
225:    "- For RowWise scaling, a and b should be float8, scales should be float, scale_a should be (", a.size(0), ", 1) and scale_b should be (1, ", b.size(1), "), and both should be contiguous.\n"
226:    "- For BlockWise 1x128 scaling, a and b should be float8, scales should be float, scale_a should be (", a.size(0), ", ", ceil_div<int64_t>(a.size(1), 128), ") and scale_b should be (", ceil_div<int64_t>(b.size(0), 128), ", ", b.size(1), "), and both should be outer-dim-major.\n"
227:    "- For BlockWise 128x128 scaling, a and b should be float8, scales should be float, scale_a should be (", ceil_div<int64_t>(a.size(0), 128), ", ", ceil_div<int64_t>(a.size(1), 128), ") and scale_b should be (", ceil_div<int64_t>(b.size(0), 128), ", ", ceil_div<int64_t>(b.size(1), 128), "), and both should be near-inner-dim-major (with 16-byte aligned strides).\n"
228:    "- For Blockwise 1x32 scaling, a and b should be float8, scales should be float8_e8m0fnu, scale_a should have ", round_up<int64_t>(a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(a.size(1), 32), 4), " elements and scale_b should have ", round_up<int64_t>(b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(b.size(0), 32), 4), " elements, and both should be contiguous.\n"
229:    "- For Blockwise 1x16 scaling, a and b should be float4 (packed 2x), scales should be float8_e4m3fn, scale_a should have ", round_up<int64_t>(a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(a.size(1) * 2, 16), 4), " elements and scale_b should have ", round_up<int64_t>(b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(b.size(0) * 2, 16), 4), " elements, and both should be contiguous.\n"
230:    "Got a.dtype()=", a.scalar_type(), ", scale_a.dtype()=", scale_a.scalar_type(), ", scale_a.size()=", scale_a.sizes(), ", scale_a.stride()=", scale_a.strides(), ", ",
239:          const Tensor& scale_a, const Tensor& scale_b,
380:          const Tensor& scale_a, const Tensor& scale_b,
391:      scale_a,
418:              scale_a, scale_b,
464:          const Tensor& /*scale_a*/, const Tensor& /*scale_b*/,
479://  - If 1-dimensional tensors are used then scale_a should be size = mat1.size(0)
486://    - `scale_a`: a tensor with the inverse scale of `mat1`, whose shape/strides/dtype depend on the scaling scheme
494:          const Tensor& scale_a,
521:      std::make_pair(ScalingType::BlockWise1x32, ScalingType::BlockWise1x32),
524:    mat1, mat2, scale_a, scale_b);
588:                      {bias_, "bias", 3}, {scale_a, "scale_a", 4}, {scale_b, "scale_b", 5},
618:        ||  (dprops->major >= 10 && (!scale_a.sizes().empty() || !scale_b.sizes().empty()))) {
626:          scale_a,
649:  else if (scaling_choice_a == ScalingType::BlockWise1x32 && scaling_choice_b == ScalingType::BlockWise1x32) {
652:    check_blockwise_e8m0fnu_arch_supported();
668:    TORCH_CHECK_NOT_IMPLEMENTED(false, "Block-wise scaling for Float8_e8m0fnu requires ROCm 7.0 or later");
673:  return _scaled_gemm(mat1, mat2, scale_a, scale_b, scaling_choice_a, scaling_choice_b, bias, use_fast_accum, out, scale_result);
678:          const Tensor& scale_a,
687:  return _scaled_mm_out_cuda(mat_a, mat_b, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out);
712:          const Tensor& scale_a, const Tensor& scale_b,
722:  TORCH_CHECK_VALUE(scale_a.numel() == 1 && scale_a.scalar_type() == kFloat, "scale_a must have 1 Float element")
728:  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, bias, use_fast_accum, out);
737:          const Tensor& scale_a, const Tensor& scale_b,
746:  TORCH_CHECK_VALUE(scale_a.size(0) == mat_a.size(0) && scale_a.size(1) == 1, "scale_a must have shape [", mat_a.size(0), ", 1], got [", scale_a.sizes(), "]");
747:  TORCH_CHECK_VALUE(scale_a.numel() == mat_a.size(0) && scale_a.scalar_type() == kFloat, "scale_a must have ", mat_a.size(0), " Float elements, got ", scale_a.numel())
752:      scale_a.stride(1) == 1 ||
753:      scale_a.size(1) == 1,
754:      "expected scale_a.stride(1) to be 1, but got ", scale_a.stride(1)
768:      ||  (dprops->major >= 10 && (!scale_a.sizes().empty() || !scale_b.sizes().empty())))) {
776:        scale_a,
798:  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, bias, use_fast_accum, out);
824:          const Tensor& scale_a, const Tensor& scale_b,
847:  // scale_a shape
849:    scale_a.size(0) == M &&
850:    scale_a.size(1) == ceil_div<int64_t>(K, 128) &&
851:    scale_a.scalar_type() == kFloat,
852:    "scale_a must have shape ", M, " x ", ceil_div<int64_t>(K, 128), " Float elements, got ", scale_a.sizes()
854:  // scale_a stride
856:    scale_a.stride(0) == 1 &&
858:      scale_a.stride(1) == M ||
859:      (scale_a.size(1) == 1 && scale_a.stride(1) == 1)
861:    "scale_a strides must be (", 1, ", ", M, "); got: ", scale_a.strides()
887:  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, bias, use_fast_accum, out);
901:          const Tensor& scale_a, const Tensor& scale_b,
923:  // scale_a shape
925:    scale_a.size(0) == round_up<int64_t>(ceil_div<int64_t>(K, 128), 4) &&
926:    scale_a.size(1) == ceil_div<int64_t>(M, 128) &&
927:    scale_a.scalar_type() == kFloat,
928:    "scale_a must have shape ", round_up<int64_t>(ceil_div<int64_t>(K, 128), 4), " x ",
929:      ceil_div<int64_t>(M, 128), " Float elements, got ", scale_a.sizes()
931:  // scale_a stride
933:    scale_a.stride(0) == 1 &&
935:      scale_a.stride(1) == round_up<int64_t>(ceil_div<int64_t>(K, 128), 4) ||
937:        scale_a.size(1) == 1 &&
aten::_scaled_mm.out(Tensor self, Tensor mat2, Tensor scale_a, Tensor scale_b, Tensor? bias=None, Tensor? scale_result=None, ScalarType? out_dtype=None, bool use_fast_accum=False, *, Tensor(a!) out) -> Tensor(a!)
Torch MXFP8 OK torch.Size([256, 256]) 0.4344482421875
cpu_cores_count 0
simd_count 1024
mem_banks_count 1
caches_count 546
io_links_count 8
p2p_links_count 1
cpu_core_id_base 0
simd_id_base 2147487744
max_waves_per_simd 8
lds_size_in_kb 160
gds_size_in_kb 0
num_gws 64
wave_front_size 64
array_count 32
simd_arrays_per_engine 1
cu_per_simd_array 9
simd_per_cu 4
max_slots_scratch_cu 32
gfx_target_version 90500
vendor_id 4098
device_id 30115
location_id 29952
domain 0
drm_render_minor 128
hive_id 15342767406038397029
num_sdma_engines 2
num_sdma_xgmi_engines 14
num_sdma_queues_per_engine 8
num_cp_queues 24
max_engine_clk_fcompute 2400
local_mem_size 0
fw_version 34
capability 2889327232
capability2 1
debug_prop 1494
sdma_fw_version 12
unique_id 12455172219662011195
num_xcc 8
max_engine_clk_ccompute 3300
/opt/venv/lib/python3.12/site-packages/flydsl/compiler/jit_function.py:828:                print(f"[flydsl.compile] FLYDSL_DUMP_IR=1 dir={dump_dir}")
/opt/venv/lib/python3.12/site-packages/flydsl/compiler/jit_function.py:913:                            "FLYDSL_DEBUG_DUMP_ASM is not supported with "
/opt/venv/lib/python3.12/site-packages/flydsl/compiler/jit_function.py:914:                            "FLYDSL_COMPILE_LLVM_DIR external codegen; use FLYDSL_DUMP_IR=1 "
/opt/venv/lib/python3.12/site-packages/flydsl/compiler/jit_function.py:1247:                "FLYDSL_RUNTIME_RUN_ONLY=1 is incompatible with FLYDSL_DUMP_IR=1: "
/opt/venv/lib/python3.12/site-packages/flydsl/compiler/jit_function.py:1259:                raise RuntimeError("FLYDSL_RUNTIME_RUN_ONLY=1 but FLYDSL_RUNTIME_CACHE_DIR is empty.")
stderr:
shared/rocroller/lib/source/KernelGraph/Transformations/AddDirect2LDS.cpp:71: FatalError(storeLDSTags.size() <= 2)
AddDirect2LDS: More than 2 ComputeIndex operation required for StoreLDSTile.
shared/rocroller/lib/source/KernelGraph/Transformations/AddDirect2LDS.cpp:71: FatalError(storeLDSTags.size() <= 2)
AddDirect2LDS: More than 2 ComputeIndex operation required for StoreLDSTile.
shared/rocroller/lib/source/KernelGraph/Transformations/AddDirect2LDS.cpp:71: FatalError(storeLDSTags.size() <= 2)
AddDirect2LDS: More than 2 ComputeIndex operation required for StoreLDSTile.
shared/rocroller/lib/source/KernelGraph/Transformations/AddDirect2LDS.cpp:71: FatalError(storeLDSTags.size() <= 2)
AddDirect2LDS: More than 2 ComputeIndex operation required for StoreLDSTile.
shared/rocroller/lib/source/KernelGraph/Transformations/AddDirect2LDS.cpp:71: FatalError(storeLDSTags.size() <= 2)
AddDirect2LDS: More than 2 ComputeIndex operation required for StoreLDSTile.<\observation|>

<|thought|>Torch 已能调用 MXFP8，但常量 scale 不能验证布局，所以先做非均匀 scale 的独立 FP32 参考检查。CK 将以官方 v3 microscaling 实例编译成共享库，用同一份输入、BF16 输出和 HIP Graph 计时。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
grep -n 'MakeArgument\|preShuffle\|stride.*scale\|Stride.*Scale\|Invoker' /home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_common.hpp
sed -n '355,500p' /home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_common.hpp
grep -n 'MakeArgument\|MakeInvoker\|IsSupported' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/device/impl/device_gemm_xdl_cshuffle_v3_mx.hpp
sed -n '1,140p' mxfp8_8192/kernels/common.py
python - <<'PY'
import torch
torch.manual_seed(42)
m=n=k=512
a=torch.randn(m,k,device='cuda').to(torch.float8_e4m3fn)
b=torch.randn(n,k,device='cuda').to(torch.float8_e4m3fn)
sa=torch.randint(125,130,(m,k//32),device='cuda',dtype=torch.uint8)
sb=torch.randint(125,130,(n,k//32),device='cuda',dtype=torch.uint8)
ref=(a.float()*torch.exp2(sa.float()-127).repeat_interleave(32,1))@(b.float()*torch.exp2(sb.float()-127).repeat_interleave(32,1)).T
for layout in ['raw','transposed','shuffle']:
    def cv(s):
        if layout=='transposed': s=s.T.contiguous()
        if layout=='shuffle':
            r,c=s.shape
            s=s.reshape(r//32,2,16,c//8,2,4).permute(0,3,5,2,4,1).contiguous()
        return s.flatten().view(torch.float8_e8m0fnu)
    try:
        out=torch._scaled_mm(a,b.T,cv(sa),cv(sb),out_dtype=torch.bfloat16)
        d=out.float()-ref
        print(layout,'nrmse', (d.norm()/ref.norm()).item(),'maxerr',d.abs().max().item(),'refnorm',ref.norm().item(),flush=True)
    except Exception as e: print(e)
PY
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
119:void preShuffleScaleBuffer_gfx950(ck::e8m0_bexp_t* src, ck::e8m0_bexp_t* dst, int MN, int K)
174:void preShuffleScaleBuffer_gfx1250(const ScaleType* src,
228:void preShuffleBuffer(const T* src, T* dst, int N, int K, int NXdl)
330:    auto Scale_Stride_BN = f_get_default_stride(K / ScaleBlockSize, N, -1, BScaleLayout{});
342:        Scale_Padded_M, K / ScaleBlockSize, Scale_Stride_AM, AScaleLayout{}));
344:        f_host_tensor_descriptor(K / ScaleBlockSize, N, Scale_Stride_BN, BScaleLayout{}));
348:        Scale_Padded_M, K / ScaleBlockSize, Scale_Stride_AM, AScaleLayout{}));
350:        f_host_tensor_descriptor(K / ScaleBlockSize, N, Scale_Stride_BN, BScaleLayout{}));
435:        preShuffleScaleBuffer_gfx950<ck::is_same_v<ALayout, Row>>(a_m_k_scale.mData.data(),
440:        preShuffleScaleBuffer_gfx950<ck::is_same_v<BRefLayout, Col>>(
445:        preShuffleScaleBuffer_gfx1250<ck::e8m0_bexp_t, ScaleBlockSize, ck::is_same_v<ALayout, Row>>(
451:        preShuffleScaleBuffer_gfx1250<ck::e8m0_bexp_t,
464:        preShuffleBuffer(b_k_n->mData.data(), b_input->mData.data(), N, K, NPerXdl);
491:    auto invoker   = device_op.MakeInvoker();
493:        device_op.MakeArgument(static_cast<ADataType*>(a_device_buf.GetDeviceBuffer()),
560:        auto ref_invoker            = ref_gemm.MakeInvoker();
562:        auto ref_argument = ref_gemm.MakeArgument(a_m_k,
        f_host_tensor_descriptor(M, N, StrideC, CLayout{})); // device result downloaded to host

    if(config.verbosity >= 0)
    {
        std::cout << "a_m_k: " << a_m_k.mDesc << std::endl;
        std::cout << "a_m_k_scale: " << a_m_k_scale.mDesc << std::endl;
        std::cout << "b_k_n: " << b_k_n->mDesc << std::endl;
        std::cout << "b_k_n_scale: " << b_k_n_scale.mDesc << std::endl;
        std::cout << "c_m_n_device_result: " << c_m_n_device_result.mDesc << std::endl;
    }

    auto a_data_element = [](float x) {
        if constexpr(ck::is_same_v<ADataType, ck::f4x2_pk_t>)
            return ck::type_convert<ADataType>(ck::float2_t(x));
        else if constexpr(ck::packed_size_v<ADataType> == 32)
            return ck::type_convert<ADataType>(ck::float32_t(x));
        else if constexpr(ck::packed_size_v<ADataType> == 16)
            return ck::type_convert<ADataType>(ck::float16_t(x));
        else
            return ck::type_convert<ADataType>(x);
    };
    auto b_data_element = [](float x) {
        if constexpr(ck::is_same_v<BDataType, ck::f4x2_pk_t>)
            return ck::type_convert<BDataType>(ck::float2_t(x));
        else if constexpr(ck::packed_size_v<BDataType> == 32)
            return ck::type_convert<BDataType>(ck::float32_t(x));
        else if constexpr(ck::packed_size_v<BDataType> == 16)
            return ck::type_convert<BDataType>(ck::float16_t(x));
        else
            return ck::type_convert<BDataType>(x);
    };

    using int_distr   = std::uniform_int_distribution<int>;
    using float_distr = std::uniform_real_distribution<float>;
    switch(config.init_method)
    {
    case 0: // Initializations for development and debugging

        ck::utils::FillConstant<ADataType>{a_data_element(0.5f)}(a_m_k);
        ck::utils::FillConstant<XDataType>{ck::type_convert<XDataType>(2.0f)}(a_m_k_scale);

        ck::utils::FillConstant<BDataType>{b_data_element(2.0f)}(*b_k_n);
        ck::utils::FillConstant<XDataType>{ck::type_convert<XDataType>(0.5f)}(b_k_n_scale);

        if(config.verbosity > 0)
        {
            std::cout << "Init A = {0.5}" << std::endl;
            std::cout << "Init A scale = {2.0}" << std::endl;
            std::cout << "Init B = {2.0}" << std::endl;
            std::cout << "Init B scale = {0.5}" << std::endl;
            std::cout << "Expect C = {K}" << std::endl;
        }
        break;

    case 1:
        a_m_k.GenerateTensorDistr(
            int_distr{-5, 5}, ck::identity{}, std::minstd_rand(time(nullptr))); // Z[-5,5]
        b_k_n->GenerateTensorDistr(int_distr{-5, 5});                           // Z[-5,5]
        static_assert(ck::is_same_v<XDataType, ck::e8m0_bexp_t>);
        a_m_k_scale.GenerateTensorDistr(int_distr{125, 128}); // scales: {0.25, 0.5, 1, 2}
        b_k_n_scale.GenerateTensorDistr(int_distr{125, 128}); // scales: {0.25, 0.5, 1, 2}
        break;
    case 2:
        a_m_k.GenerateTensorDistr(
            float_distr{-2.0, 2.0}, ck::identity{}, std::minstd_rand(time(nullptr))); // R[-2,2]
        a_m_k_scale.GenerateTensorDistr(float_distr{powf(2.0f, -125.0f), 1.0f});

        b_k_n->GenerateTensorDistr(float_distr{-2.0, 2.0});
        b_k_n_scale.GenerateTensorDistr(float_distr{powf(2.0f, -125.0f), 1.0f});
        break;

    default:
        if(config.verbosity > 0)
        {
            std::cout << "NOTE: No input data initialization." << std::endl;
        }
    }

    if(ck::get_warp_size() == 64)
    {
        preShuffleScaleBuffer_gfx950<ck::is_same_v<ALayout, Row>>(a_m_k_scale.mData.data(),
                                                                  a_shuffled_scale.mData.data(),
                                                                  Scale_Padded_M,
                                                                  K / ScaleBlockSize);

        preShuffleScaleBuffer_gfx950<ck::is_same_v<BRefLayout, Col>>(
            b_k_n_scale.mData.data(), b_shuffled_scale.mData.data(), N, K / ScaleBlockSize);
    }
    else if(ck::get_warp_size() == 32)
    {
        preShuffleScaleBuffer_gfx1250<ck::e8m0_bexp_t, ScaleBlockSize, ck::is_same_v<ALayout, Row>>(
            a_m_k_scale.mData.data(),
            a_shuffled_scale.mData.data(),
            Scale_Padded_M,
            K / ScaleBlockSize);

        preShuffleScaleBuffer_gfx1250<ck::e8m0_bexp_t,
                                      ScaleBlockSize,
                                      ck::is_same_v<BRefLayout, Col>>(
            b_k_n_scale.mData.data(), b_shuffled_scale.mData.data(), N, K / ScaleBlockSize);
    }
    else
    {
        throw std::runtime_error("wrong! Scale pre-shuffle unsupported warp size");
    }

    if constexpr(BPreShuffle)
    {
        int NPerXdl = 16; // Fixed 16
        preShuffleBuffer(b_k_n->mData.data(), b_input->mData.data(), N, K, NPerXdl);
    }

    if(config.verbosity > 0)
        std::cout << "Device memory allocation..." << std::endl;
    DeviceMem a_device_buf(sizeof(ADataType) * a_m_k.GetElementSpaceSize());
    DeviceMem a_scale_device_buf(sizeof(XDataType) * a_m_k_scale.GetElementSpaceSize());
    DeviceMem b_device_buf(sizeof(BDataType) * b_k_n->GetElementSpaceSize());
    DeviceMem b_scale_device_buf(sizeof(XDataType) * b_k_n_scale.GetElementSpaceSize());
    DeviceMem c_device_buf(sizeof(CDataType) * c_m_n_device_result.GetElementSpaceSize());

    if(config.verbosity > 0)
        std::cout << "Upload data to device..." << std::endl;
    a_device_buf.ToDevice(a_m_k.mData.data());
    a_scale_device_buf.ToDevice(a_shuffled_scale.mData.data());
    b_device_buf.ToDevice(b_input->mData.data());
    b_scale_device_buf.ToDevice(b_shuffled_scale.mData.data());

    if(config.verbosity > 0)
        std::cout << "Done." << std::endl;

    auto a_element_op = AElementOp{};
    auto b_element_op = BElementOp{};
    auto c_element_op = CElementOp{};

    // run GEMM
    auto device_op = DeviceOpInstance{};
    auto invoker   = device_op.MakeInvoker();
    auto argument =
        device_op.MakeArgument(static_cast<ADataType*>(a_device_buf.GetDeviceBuffer()),
                               static_cast<XPackedDataType*>(a_scale_device_buf.GetDeviceBuffer()),
                               static_cast<BDataType*>(b_device_buf.GetDeviceBuffer()),
                               static_cast<XPackedDataType*>(b_scale_device_buf.GetDeviceBuffer()),
                               static_cast<CDataType*>(c_device_buf.GetDeviceBuffer()),
                               M,
                               N,
                               K,
683:    static bool IsSupportedArgument(const Argument& arg)
783:            std::cerr << "Unexpected error in IsSupportedArgument." << std::endl;
790:    bool IsSupportedArgument(const BaseArgument* p_arg) override
792:        return IsSupportedArgument(*dynamic_cast<const Argument*>(p_arg));
795:    static auto MakeArgument(const ADataType* p_a,
832:    static auto MakeInvoker() { return Invoker{}; }
835:    std::unique_ptr<BaseArgument> MakeArgumentPointer(const void* p_a,
873:    std::unique_ptr<BaseInvoker> MakeInvokerPointer() override
from threading import Lock
from typing import Any, Callable

_compiled_cache_lock = Lock()


def run_cached(
    jit_func: Any,
    *compile_args: Any,
    constexpr_param: Any,
    compiler: Callable[..., Any],
    dispatch_args: tuple[Any, ...],
) -> Any:
    """Cache a layout-dynamic FlyDSL dispatcher by constexpr param."""
    cache_key = constexpr_param.__cache_signature__()
    compiled_cache = getattr(jit_func, "_compiled_cache", None)
    if compiled_cache is not None:
        compiled = compiled_cache.get(cache_key)
        if compiled is not None:
            compiled(*dispatch_args)
            return compiled

    dispatch_after_wait = False
    with _compiled_cache_lock:
        compiled_cache = getattr(jit_func, "_compiled_cache", None)
        if compiled_cache is None:
            compiled_cache = {}
            jit_func._compiled_cache = compiled_cache

        compiled = compiled_cache.get(cache_key)
        if compiled is None:
            compiled = compiler(jit_func, *compile_args)
            compiled_cache[cache_key] = compiled
        else:
            dispatch_after_wait = True

    if dispatch_after_wait:
        compiled(*dispatch_args)
    return compiled
raw nrmse 0.0033066379837691784 maxerr 3.51678466796875 refnorm 49717.6328125
transposed nrmse 1.1648331880569458 maxerr 753.1279296875 refnorm 49717.6328125
shuffle nrmse 1.1707329750061035 maxerr 701.371826171875 refnorm 49717.6328125
stderr:
[empty]<\observation|>

<|thought|>非均匀 scale 验证显示 Torch 使用原始行优先 scale，CK 官方实例则需要 scale-only 重排（数据无需重排）。我会明确记录这项准备成本不在 kernel-only 图内，避免不等价比较。现在落地基准脚本、CK 适配器及首个 FlyDSL 基线。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
sed -n '795,835p' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/device/impl/device_gemm_xdl_cshuffle_v3_mx.hpp
sed -n '490,525p' /home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_common.hpp
grep -n 'XPackedDataType' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/device/impl/device_gemm_xdl_cshuffle_v3_mx.hpp | head
python - <<'PY'
from pathlib import Path
p=Path('/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling/gemm_mx_fp8.cpp')
s=p.read_text().split('int main(')[0].replace('using CDataType        = ck::half_t;','using CDataType        = ck::bhalf_t;')
s += '''
extern "C" int ck_mxfp8(void* a, void* sa, void* b, void* sb, void* c, int m, int n, int k, void* stream) {
  using XPack = ck::e8m0_bexp_t;
  auto arg = DeviceOpInstance::MakeArgument(
      static_cast<ADataType*>(a), static_cast<XPack*>(sa),
      static_cast<BDataType*>(b), static_cast<XPack*>(sb),
      static_cast<CDataType*>(c), m,n,k,k,k,n,
      PassThrough{}, PassThrough{}, PassThrough{}, 1);
  if(!DeviceOpInstance::IsSupportedArgument(arg)) return -1;
  DeviceOpInstance::MakeInvoker().Run(arg, StreamConfig{static_cast<hipStream_t>(stream), false});
  return 0;
}
'''
Path('mxfp8_8192/ck_adapter.cpp').write_text(s)
PY
cat > mxfp8_8192/build_ck.sh <<'SH'
#!/bin/bash
set -eu
cd "$(dirname "$0")"
CK=${CK_ROOT:-/home/yuxu/aiter/3rdparty/composable_kernel}
/opt/rocm/bin/hipcc -std=c++17 -O3 --offload-arch=gfx950 -fPIC -shared \
 -I"$CK/include" -I"$CK/library/include" -I"$CK/example/67_gemm_microscaling" \
 ck_adapter.cpp -o libck_mxfp8.so
SH
chmod +x mxfp8_8192/build_ck.sh
mxfp8_8192/build_ck.sh > mxfp8_8192/artifacts/build_ck.log 2>&1 & echo "CK compile PID=$!"
cat > mxfp8_8192/bench.py <<'PY'
"""Reproducible MXFP8 graph benchmark; all data generation is outside timing."""
import argparse, ctypes, json, os, time
from pathlib import Path
import numpy as np
import torch
from kernels.scaled_gemm_gfx950 import scaled_gemm
ROOT=Path(__file__).resolve().parent
CONFIGS={
 'M0':dict(block_m=128,block_n=128,block_k=128,stages=2,m_waves=2,n_waves=2,use_half_tile_interleaved=False),
 'M1':dict(block_m=256,block_n=256,block_k=128,stages=2,m_waves=2,n_waves=4,use_half_tile_interleaved=False),
 'M2':dict(block_m=256,block_n=256,block_k=128,stages=2,m_waves=2,n_waves=4,use_half_tile_interleaved=True),
}
def inputs(m,n,k,seed=42):
    torch.manual_seed(seed)
    a=torch.randn(m,k,device='cuda').to(torch.float8_e4m3fn)
    b=torch.randn(n,k,device='cuda').to(torch.float8_e4m3fn)
    sa=torch.randint(125,130,(m,k//32),device='cuda',dtype=torch.uint8)
    sb=torch.randint(125,130,(n,k//32),device='cuda',dtype=torch.uint8)
    return a,b,sa,sb
def shuffle(s):
    r,c=s.shape
    return s.reshape(r//32,2,16,c//8,2,4).permute(0,3,5,2,4,1).contiguous()
def reference(inp):
    a,b,sa,sb=inp
    torch.backends.cuda.matmul.allow_tf32=False
    return (a.float()*torch.exp2(sa.float()-127).repeat_interleave(32,1)) @ (b.float()*torch.exp2(sb.float()-127).repeat_interleave(32,1)).T
def check(out,ref):
    d=out.float()-ref
    rms=ref.square().mean().sqrt()
    stats=dict(nrmse=(d.norm()/ref.norm()).item(), max_abs=d.abs().max().item(),
               max_over_rms=(d.abs().max()/rms).item(),finite=bool(torch.isfinite(out).all()))
    # Predefined BF16 acceptance gates; do not loosen for candidates.
    stats['pass']=stats['finite'] and stats['nrmse']<0.005 and stats['max_over_rms']<0.04
    if not stats['pass']: raise AssertionError(stats)
    return stats
def make_runner(name, inp, config=None):
    a,b,sa,sb=inp; m,k=a.shape;n=b.shape[0]
    c=torch.empty((m,n),device='cuda',dtype=torch.bfloat16)
    if name=='Torch':
        tsa=sa.view(torch.float8_e8m0fnu);tsb=sb.view(torch.float8_e8m0fnu);bt=b.T
        def fn(): return torch.ops.aten._scaled_mm.out(a,bt,tsa,tsb,out_dtype=torch.bfloat16,use_fast_accum=False,out=c)
    elif name=='CK':
        lib=ctypes.CDLL(str(ROOT/'libck_mxfp8.so'))
        f=lib.ck_mxfp8
        f.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*3+[ctypes.c_void_p]; f.restype=ctypes.c_int
        csa,csb=shuffle(sa),shuffle(sb)
        stream=torch.cuda.current_stream().cuda_stream
        args=[x.data_ptr() for x in [a,csa,b,csb,c]]+[m,n,k,stream]
        def fn():
            if f(*args)!=0: raise RuntimeError("CK unsupported")
            return c
    else:
        cfg=CONFIGS[name] if config is None else config;bt=b.T
        def fn(): return scaled_gemm(a,bt,sa,sb,out=c,user_kwargs=cfg)
    return fn,c
def capture(fn, launches):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(launches): fn()
    return g
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--variants',default='Torch,CK,M0')
    ap.add_argument('--shape',nargs=3,type=int,default=[8192]*3)
    ap.add_argument('--rounds',type=int,default=15)
    ap.add_argument('--launches',type=int,default=64)
    ap.add_argument('--output',default='results/bench.json')
    ap.add_argument('--config',default=None)
    ap.add_argument('--probe',action='store_true')
    ap.add_argument('--no-check',action='store_true')
    args=ap.parse_args()
    m,n,k=args.shape; inp=inputs(m,n,k)
    ref=None if args.no_check else reference(inp)
    names=args.variants.split(',')
    runs={}; correctness={}
    cfg=json.loads(args.config) if args.config else None
    for name in names:
        fn,out=make_runner(name,inp,cfg)
        for _ in range(3):fn()
        torch.cuda.synchronize()
        if ref is not None:correctness[name]=check(out,ref)
        print('ready',name,correctness.get(name),flush=True)
        runs[name]=(fn,out)
    if args.probe:
        for _ in range(6):
            for fn,out in runs.values():fn()
        torch.cuda.synchronize();return
    del ref
    graphs={name:capture(fn,args.launches) for name,(fn,_) in runs.items()}
    for _ in range(8):
        for g in graphs.values():g.replay()
    torch.cuda.synchronize()
    samples={name:[] for name in names}
    for r in range(args.rounds):
        start=(r//2)%len(names); order=names[start:]+names[:start]
        if r%2:order=order[::-1]
        for name in order:
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record();graphs[name].replay();end.record();end.synchronize()
            samples[name].append(begin.elapsed_time(end)*1000/args.launches)
    summary={}
    for name,raw in samples.items():
        med=float(np.median(raw)); summary[name]=dict(us=med,tflops=2*m*n*k/med/1e6,p10_us=float(np.percentile(raw,10)),p90_us=float(np.percentile(raw,90)))
        print(name,summary[name],flush=True)
    result=dict(shape=args.shape,mode='HIP graph, hot/reused inputs, preallocated output, no profiler',launches=args.launches,rounds=args.rounds,
        samples_us=samples,summary=summary,correctness=correctness,configs=cfg or CONFIGS,
        torch=torch.__version__,hip=torch.version.hip,visible=os.getenv('HIP_VISIBLE_DEVICES'),timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    path=ROOT/args.output;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
PY
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M0" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-M0" python bench.py --variants M0 --shape 512 512 512 --rounds 3 --launches 8 --output results/smoke_M0.json > artifacts/smoke_M0.log 2>&1
tail -35 artifacts/smoke_M0.log
tail -20 artifacts/build_ck.log
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
    static auto MakeArgument(const ADataType* p_a,
                             const AScaleDataType* p_a_scale,
                             const BDataType* p_b,
                             const BScaleDataType* p_b_scale,
                             CDataType* p_c,
                             index_t M,
                             index_t N,
                             index_t K,
                             index_t StrideA,
                             index_t StrideScaleA,
                             index_t StrideB,
                             index_t StrideScaleB,
                             index_t StrideC,
                             index_t KBatch,
                             AElementwiseOperation a_element_op,
                             BElementwiseOperation b_element_op,
                             CElementwiseOperation c_element_op)
    {
        return Argument{p_a,
                        p_a_scale,
                        p_b,
                        p_b_scale,
                        p_c,
                        M,
                        N,
                        K,
                        StrideA,
                        StrideScaleA,
                        StrideB,
                        StrideScaleB,
                        StrideC,
                        KBatch,
                        a_element_op,
                        b_element_op,
                        c_element_op};
    }

    static auto MakeInvoker() { return Invoker{}; }

    // polymorphic
    std::unique_ptr<BaseArgument> MakeArgumentPointer(const void* p_a,
    auto device_op = DeviceOpInstance{};
    auto invoker   = device_op.MakeInvoker();
    auto argument =
        device_op.MakeArgument(static_cast<ADataType*>(a_device_buf.GetDeviceBuffer()),
                               static_cast<XPackedDataType*>(a_scale_device_buf.GetDeviceBuffer()),
                               static_cast<BDataType*>(b_device_buf.GetDeviceBuffer()),
                               static_cast<XPackedDataType*>(b_scale_device_buf.GetDeviceBuffer()),
                               static_cast<CDataType*>(c_device_buf.GetDeviceBuffer()),
                               M,
                               N,
                               K,
                               StrideA,
                               Scale_Stride_AM,
                               StrideB,
                               Scale_Stride_BN,
                               StrideC,
                               KBatch,
                               a_element_op,
                               b_element_op,
                               c_element_op);

    if(!device_op.IsSupportedArgument(argument))
    {
        throw std::runtime_error("wrong!\n"
                                 "Provided combination of compilation and runtime parameters is "
                                 "not consistent with the supported device_gemm arguments.");
    }

    std::size_t total_size =
        a_m_k.GetElementSpaceSizeInBytes() + b_k_n->GetElementSpaceSizeInBytes() +
        a_m_k_scale.GetElementSpaceSizeInBytes() + b_k_n_scale.GetElementSpaceSizeInBytes() +
        a_shuffled_scale.GetElementSpaceSizeInBytes() +
        b_shuffled_scale.GetElementSpaceSizeInBytes();
    const auto total_cnt     = ck::math::integer_divide_ceil(512 * 1024 * 1024, total_size);
    const int rotating_count = std::max(1, std::min(config.repeat, static_cast<int>(total_cnt)));
    if(config.verbosity > 0)
CK compile PID=822746
[flydsl.compile] FLYDSL_DUMP_IR=1 dir=/home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0
[flydsl.compile] dump 00_origin -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/00_origin.mlir
[flydsl.compile] dump 01_fly_rewrite_func_signature -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/01_fly_rewrite_func_signature.mlir
[flydsl.compile] dump 02_fly_canonicalize -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/02_fly_canonicalize.mlir
[flydsl.compile] dump 03_fly_layout_lowering -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/03_fly_layout_lowering.mlir
[flydsl.compile] dump 04_fly_int_swizzle_simplify -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/04_fly_int_swizzle_simplify.mlir
[flydsl.compile] dump 05_canonicalize -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/05_canonicalize.mlir
[flydsl.compile] dump 06_fly_convert_atom_call_to_ssa_form -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/06_fly_convert_atom_call_to_ssa_form.mlir
[flydsl.compile] dump 07_fly_promote_regmem_to_vectorssa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/07_fly_promote_regmem_to_vectorssa.mlir
[flydsl.compile] dump 08_convert_fly_to_rocdl -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/08_convert_fly_to_rocdl.mlir
[flydsl.compile] dump 09_canonicalize -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/09_canonicalize.mlir
[flydsl.compile] dump 10_convert_scf_to_cf_cse_convert_rocdl_fastmath_ops_convert_gpu_to_rocdl -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/10_convert_scf_to_cf_cse_convert_rocdl_fastmath_ops_convert_gpu_to_rocdl.mlir
[flydsl.compile] dump 11_rocdl_attach_target -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/11_rocdl_attach_target.mlir
[flydsl.compile] dump 12_convert_scf_to_cf -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/12_convert_scf_to_cf.mlir
[flydsl.compile] dump 13_convert_cf_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/13_convert_cf_to_llvm.mlir
[flydsl.compile] dump 14_gpu_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/14_gpu_to_llvm.mlir
[flydsl.compile] dump 15_convert_vector_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/15_convert_vector_to_llvm.mlir
[flydsl.compile] dump 16_convert_arith_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/16_convert_arith_to_llvm.mlir
[flydsl.compile] dump 17_convert_func_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/17_convert_func_to_llvm.mlir
[flydsl.compile] dump 18_reconcile_unrealized_casts -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/18_reconcile_unrealized_casts.mlir
[flydsl.compile] dump 19_gpu_module_to_binary -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/19_gpu_module_to_binary.mlir
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M0/hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0/21_final_isa.s
ready M0 {'nrmse': 0.0016554838512092829, 'max_abs': 1.957763671875, 'max_over_rms': 0.020161358639597893, 'finite': True, 'pass': True}
M0 {'us': 6.190000101923943, 'tflops': 43.36598571566523, 'p10_us': 6.178100034594536, 'p90_us': 6.205999851226807}
  801 |                              index_t N,
      |                              ~~~~~~~~~~
  802 |                              index_t K,
      |                              ~~~~~~~~~~
  803 |                              index_t StrideA,
      |                              ~~~~~~~~~~~~~~~~
  804 |                              index_t StrideScaleA,
      |                              ~~~~~~~~~~~~~~~~~~~~~
  805 |                              index_t StrideB,
      |                              ~~~~~~~~~~~~~~~~
  806 |                              index_t StrideScaleB,
      |                              ~~~~~~~~~~~~~~~~~~~~~
  807 |                              index_t StrideC,
      |                              ~~~~~~~~~~~~~~~~
  808 |                              index_t KBatch,
      |                              ~~~~~~~~~~~~~~~
  809 |                              AElementwiseOperation a_element_op,
      |                              ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  810 |                              BElementwiseOperation b_element_op,
      |                              ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
stderr:
[empty]<\observation|>

<|thought|>M0 小尺寸正确性已通过，ASM 已成功导出。CK 编译失败是适配器参数顺序漏了两项 scale stride，按本机 CK API 修正；同时正式测 8192³，并采集 M0 Thread Trace，区分 LDS/VMEM 等待和矩阵指令执行。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
python - <<'PY'
from pathlib import Path
p=Path('mxfp8_8192/ck_adapter.cpp')
s=p.read_text().replace('m,n,k,k,k,n,\n      PassThrough{}, PassThrough{}, PassThrough{}, 1','m,n,k,k,k/32,k,k/32,n,1,\n      PassThrough{}, PassThrough{}, PassThrough{}')
p.write_text(s)
PY
mxfp8_8192/build_ck.sh > mxfp8_8192/artifacts/build_ck.log 2>&1
tail -15 mxfp8_8192/artifacts/build_ck.log
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M0" python bench.py --variants Torch,CK,M0 --output results/M0.json > artifacts/bench_M0.log 2>&1
tail -30 artifacts/bench_M0.log
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M0" rocprofv3 --att --att-library-path /home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/lib --att-shader-engine-mask 1 --att-target-cu 1 --att-simd-select 15 --kernel-include-regex hgemm_mxfp8 --kernel-iteration-range 5 --output-format csv --output-directory profiles/att-M0 -- python bench.py --variants M0 --probe --no-check > artifacts/att_M0.log 2>&1
tail -30 artifacts/att_M0.log
find profiles/att-M0 -type f | head -25
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
In file included from ck_adapter.cpp:5:
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/device/impl/device_gemm_xdl_cshuffle_v3_mx.hpp:672:23: error: static assertion failed due to requirement 'is_scale_mfma_data_type<ck::f8_fnuz_t>()': Only microscaling formats are supported for ADataType and BDataType
  672 |         static_assert(is_scale_mfma_data_type<ADataType>() && is_scale_mfma_data_type<BDataType>(),
      |                       ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/device/impl/device_gemm_xdl_cshuffle_v3_mx.hpp:685:23: note: in instantiation of member function 'ck::tensor_operation::device::DeviceGemmMX_Xdl_CShuffleV3<ck::tensor_layout::gemm::RowMajor, ck::tensor_layout::gemm::ColumnMajor, ck::tensor_layout::gemm::RowMajor, ck::f8_fnuz_t, ck::e8m0_bexp_t, ck::f8_fnuz_t, ck::e8m0_bexp_t, __bf16, float, __bf16, ck::tensor_operation::element_wise::PassThrough, ck::tensor_operation::element_wise::PassThrough, ck::tensor_operation::element_wise::PassThrough, ck::tensor_operation::device::GemmSpecialization::Default, 32, 256, 128, 128, 256, 16, 16, 16, 16, 4, 4, ck::Sequence<16, 16, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, true, ck::Sequence<16, 16, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, true, 2, 2, ck::Sequence<1, 32, 1, 8>, 8, ck::BlockGemmPipelineScheduler::Intrawave, ck::BlockGemmPipelineVersion::v3>::IsValidCompilationParameter' requested here
  685 |         if constexpr(!IsValidCompilationParameter())
      |                       ^
ck_adapter.cpp:89:25: note: in instantiation of member function 'ck::tensor_operation::device::DeviceGemmMX_Xdl_CShuffleV3<ck::tensor_layout::gemm::RowMajor, ck::tensor_layout::gemm::ColumnMajor, ck::tensor_layout::gemm::RowMajor, ck::f8_fnuz_t, ck::e8m0_bexp_t, ck::f8_fnuz_t, ck::e8m0_bexp_t, __bf16, float, __bf16, ck::tensor_operation::element_wise::PassThrough, ck::tensor_operation::element_wise::PassThrough, ck::tensor_operation::element_wise::PassThrough, ck::tensor_operation::device::GemmSpecialization::Default, 32, 256, 128, 128, 256, 16, 16, 16, 16, 4, 4, ck::Sequence<16, 16, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, true, ck::Sequence<16, 16, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, true, 2, 2, ck::Sequence<1, 32, 1, 8>, 8, ck::BlockGemmPipelineScheduler::Intrawave, ck::BlockGemmPipelineVersion::v3>::IsSupportedArgument' requested here
   89 |   if(!DeviceOpInstance::IsSupportedArgument(arg)) return -1;
      |                         ^
1 error generated when compiling for gfx950.
failed to execute:/opt/rocm-7.2.4/lib/llvm/bin/clang++  --offload-arch=gfx950 --driver-mode=g++ --hip-link  -std=c++17 -O3 -fPIC -shared -I/home/yuxu/aiter/3rdparty/composable_kernel/include -I/home/yuxu/aiter/3rdparty/composable_kernel/library/include -I/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling -x hip ck_adapter.cpp -o "libck_mxfp8.so"
Traceback (most recent call last):
  File "/home/yuxu/experiments/agent/mxfp8_8192/bench.py", line 111, in <module>
    if __name__=='__main__':main()
                            ^^^^^^
  File "/home/yuxu/experiments/agent/mxfp8_8192/bench.py", line 83, in main
    if ref is not None:correctness[name]=check(out,ref)
                                         ^^^^^^^^^^^^^^
  File "/home/yuxu/experiments/agent/mxfp8_8192/bench.py", line 34, in check
    if not stats['pass']: raise AssertionError(stats)
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: {'nrmse': 0.003304682672023773, 'max_abs': 15.621826171875, 'max_over_rms': 0.040462467819452286, 'finite': True, 'pass': False}
W20260913 07:16:56.215069 139843625947648 simple_timer.cpp:55] [rocprofv3] tool initialization ::     0.029889 sec
W20260913 07:16:56.215314 139843625947648 simple_timer.cpp:55] [rocprofv3] 'python bench.py --variants M0 --probe --no-check' ::     0.000000 sec
W20260913 07:16:57.766624 139843625947648 tool.cpp:2422] HSA version 8.20.4 initialized (instance=0)
E20260913 07:16:57.808083 139843625947648 output_stream.cpp:111] Opened result file: profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_1.out
E20260913 07:16:57.838178 139843625947648 output_stream.cpp:111] Opened result file: profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_2.out
E20260913 07:16:57.854139 139843625947648 output_stream.cpp:111] Opened result file: profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_3.out
E20260913 07:16:57.888065 139843625947648 output_stream.cpp:111] Opened result file: profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_4.out
W20260913 07:16:59.349018 138817390642880 simple_timer.cpp:55] [rocprofv3] tool initialization ::     0.028927 sec
W20260913 07:16:59.351226 138817390642880 simple_timer.cpp:55] [rocprofv3] '/opt/rocm/llvm/bin/ld.lld -shared /tmp/kernel4a-34371a.o -o /tmp/kernel-dfbf13.hsaco' ::     0.000000 sec
E20260913 07:16:59.385422 139843625947648 output_stream.cpp:111] Opened result file: profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_5.out
ready M0 None
E20260913 07:16:59.399968 139836455384768 output_stream.cpp:111] Opened result file: profiles/att-M0/mi355-gpu-45/822929_44699_shader_engine_0_12.att
W20260913 07:16:59.639028 139843625947648 simple_timer.cpp:55] [rocprofv3] 'python bench.py --variants M0 --probe --no-check' ::     3.423714 sec
E20260913 07:16:59.728677 139843625947648 output_stream.cpp:111] Opened result file: profiles/att-M0/mi355-gpu-45/822929_agent_info.csv
W20260913 07:17:01.267243 139843625947648 simple_timer.cpp:55] [rocprofv3] output generation ::     1.540930 sec
W20260913 07:17:01.267636 139843625947648 simple_timer.cpp:55] [rocprofv3] tool finalization ::     1.541333 sec
profiles/att-M0/mi355-gpu-45/822929_44699_shader_engine_0_12.att
profiles/att-M0/mi355-gpu-45/822929_agent_info.csv
profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_1.out
profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_2.out
profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_3.out
profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_4.out
profiles/att-M0/mi355-gpu-45/822929_gfx950_code_object_id_5.out
profiles/att-M0/stats_ui_output_agent_44699_dispatch_12.csv
profiles/att-M0/ui_output_agent_44699_dispatch_12/code.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/filenames.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/occupancy.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/realtime.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv0.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv1.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv2.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv3.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv4.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv5.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv6.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl0_wv7.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl1_wv0.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl1_wv1.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl1_wv2.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl1_wv3.json
profiles/att-M0/ui_output_agent_44699_dispatch_12/se0_sm0_sl1_wv4.json
stderr:
[empty]<\observation|>

<|thought|>Thread Trace 已真实采集并解码成功。发现两个需要如实保留的问题：CK 默认 typedef 选成了 FNUZ，需显式改为 OCP E4M3；Torch 在 8192³ 的最大误差略超预设门限，因此不放宽门限，会在对比图旁标记其数值检查结果，FlyDSL 仍按原门限验收。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
grep -nE 'f8_ocp|f8_t =|CK_USE' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/data_type.hpp | head -35
head -15 mxfp8_8192/profiles/att-M0/stats*.csv
python - <<'PY'
from pathlib import Path
p=Path('mxfp8_8192/ck_adapter.cpp');s=p.read_text().replace('ck::f8_t','ck::f8_ocp_t');p.write_text(s)
p=Path('mxfp8_8192/bench.py');s=p.read_text().replace('def check(out,ref):','def check(out,ref,strict=True):').replace("if not stats['pass']: raise AssertionError(stats)","if strict and not stats['pass']: raise AssertionError(stats)").replace('correctness[name]=check(out,ref)','correctness[name]=check(out,ref,strict=name not in ("Torch","CK"))');p.write_text(s)
PY
mxfp8_8192/build_ck.sh > mxfp8_8192/artifacts/build_ck.log 2>&1
tail -12 mxfp8_8192/artifacts/build_ck.log
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M0" python bench.py --variants Torch,CK,M0 --output results/M0.json > artifacts/bench_M0.log 2>&1
tail -20 artifacts/bench_M0.log
python - <<'PY'
import pandas as pd
from pathlib import Path
f=next(Path('profiles/att-M0').glob('stats*.csv'));df=pd.read_csv(f)
print(df.columns)
print(df.head().to_string(index=False))
for col in ['Latency','Stall','Duration','Hitcount','Cycles']:
    if col in df.columns:print(df.sort_values(col,ascending=False).head(12).to_string(index=False))
PY
rocprofv3-avail list --agent > artifacts/agents.txt 2>&1
rocprofv3-avail info --pmc SQ_LDS_BANK_CONFLICT SQ_WAIT_INST_LDS SQ_INSTS_MFMA SQ_WAIT_ANY > artifacts/pmc-info.txt 2>&1
head -25 artifacts/pmc-info.txt
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
32:#if CK_USE_LLVM_BUILTIN_BF16
397:struct scalar_type<f8_ocp_t>
399:    using type                           = typename f8_ocp_t::data_type;
404:struct scalar_type<bf8_ocp_t>
406:    using type                           = typename bf8_ocp_t::data_type;
"CodeObj","Vaddr","Instruction","Hitcount","Latency","Stall","Idle","Source"
5,7680,"; hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0",0,0,0,0,""
5,7680,"s_load_dwordx8 s[12:19], s[4:5], 0xc0",64,276,20,1984,""
5,7688,"v_lshrrev_b32_e32 v71, 3, v0",64,460,204,0,""
5,7692,"s_load_dwordx2 s[28:29], s[4:5], 0x60",64,292,32,0,""
5,7700,"s_waitcnt lgkmcnt(0)",64,7616,7616,0,""
5,7704,"s_load_dword s19, s[4:5], 0x70",64,312,52,0,""
5,7712,"v_lshlrev_b32_e32 v5, 4, v0",64,824,568,0,""
5,7716,"v_lshrrev_b32_e32 v8, 6, v0",64,420,160,0,""
5,7720,"s_add_i32 s2, s13, 0x7f",64,316,60,0,""
5,7728,"s_ashr_i32 s0, s2, 31",64,256,0,0,""
5,7732,"s_lshr_b32 s0, s0, 25",64,296,40,0,""
5,7736,"s_add_i32 s0, s2, s0",64,260,4,0,""
5,7740,"s_ashr_i32 s6, s0, 7",64,344,88,0,""
5,7744,"s_and_b32 s0, s0, 0xffffff80",64,312,56,0,""
      |                            ^   ~~~~~~~~~~~~~~~~~~~~~~
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_xdlops.hpp:1108:28: note: candidate function template not viable: no known conversion from 'const non_native_vector_base<ck::f8_ocp_t, 32, [...]>' to 'const non_native_vector_base<ck::f6_pk_t<unsigned _BitInt(6), 32>, 1, [...]>' for 1st argument
 1108 |     __device__ static void Run(const bf6x32_t& reg_a,
      |                            ^   ~~~~~~~~~~~~~~~~~~~~~
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_xdlops.hpp:1141:28: note: candidate function template not viable: no known conversion from 'const non_native_vector_base<ck::f8_ocp_t, 32, [...]>' to 'const non_native_vector_base<ck::f6_pk_t<unsigned _BitInt(6), 16>, 2, [...]>' for 1st argument
 1141 |     __device__ static void Run(const bf6x16x2_t& reg_a,
      |                            ^   ~~~~~~~~~~~~~~~~~~~~~~~
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_xdlops.hpp:1189:28: note: candidate function template not viable: no known conversion from 'const non_native_vector_base<ck::f8_ocp_t, 32, [...]>' to 'const non_native_vector_base<ck::f4x2_pk_t, 16, [...]>' for 1st argument
 1189 |     __device__ static void Run(const f4x32_t& reg_a,
      |                            ^   ~~~~~~~~~~~~~~~~~~~~
8 errors generated when compiling for gfx950.
failed to execute:/opt/rocm-7.2.4/lib/llvm/bin/clang++  --offload-arch=gfx950 --driver-mode=g++ --hip-link  -std=c++17 -O3 -fPIC -shared -I/home/yuxu/aiter/3rdparty/composable_kernel/include -I/home/yuxu/aiter/3rdparty/composable_kernel/library/include -I/home/yuxu/aiter/3rdparty/composable_kernel/example/67_gemm_microscaling -x hip ck_adapter.cpp -o "libck_mxfp8.so"
ready Torch {'nrmse': 0.003304682672023773, 'max_abs': 15.621826171875, 'max_over_rms': 0.040462467819452286, 'finite': True, 'pass': False}
Traceback (most recent call last):
  File "/home/yuxu/experiments/agent/mxfp8_8192/bench.py", line 111, in <module>
    if __name__=='__main__':main()
                            ^^^^^^
  File "/home/yuxu/experiments/agent/mxfp8_8192/bench.py", line 80, in main
    fn,out=make_runner(name,inp,cfg)
           ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/yuxu/experiments/agent/mxfp8_8192/bench.py", line 43, in make_runner
    lib=ctypes.CDLL(str(ROOT/'libck_mxfp8.so'))
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.12/ctypes/__init__.py", line 379, in __init__
    self._handle = _dlopen(self._name, mode)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^
OSError: /home/yuxu/experiments/agent/mxfp8_8192/libck_mxfp8.so: cannot open shared object file: No such file or directory
Index(['CodeObj', 'Vaddr', 'Instruction', 'Hitcount', 'Latency', 'Stall',
       'Idle', 'Source'],
      dtype='object')
 CodeObj  Vaddr                                                 Instruction  Hitcount  Latency  Stall  Idle  Source
       5   7680 ; hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0         0        0      0     0     NaN
       5   7680                       s_load_dwordx8 s[12:19], s[4:5], 0xc0        64      276     20  1984     NaN
       5   7688                                v_lshrrev_b32_e32 v71, 3, v0        64      460    204     0     NaN
       5   7692                       s_load_dwordx2 s[28:29], s[4:5], 0x60        64      292     32     0     NaN
       5   7700                                        s_waitcnt lgkmcnt(0)        64     7616   7616     0     NaN
 CodeObj  Vaddr                                     Instruction  Hitcount  Latency   Stall  Idle  Source
       5   9296                                       s_barrier      8064  1022264 1005392     0     NaN
       5   9560   buffer_load_dword v103, s[24:27], 0 offen lds      4032   874040  857816     0     NaN
       5   9292                              s_waitcnt vmcnt(0)      4032   730612  730612     0     NaN
       5   9536   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   575732  559340 30756     NaN
       5   9376 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   415908  399728 31432     NaN
       5   9516   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   365136  348924 30236     NaN
       5   9476   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   335952  319772     0     NaN
       5   9456   buffer_load_dword v103, s[28:31], 0 offen lds      4032   330364  313920     0     NaN
       5   9496   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   292644  276420 28368     NaN
       5   9316 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   270764  254576     0     NaN
       5   9356 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   266296  250108 31108     NaN
       5   9336 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   213388  197140 30720     NaN
 CodeObj  Vaddr                                     Instruction  Hitcount  Latency   Stall  Idle  Source
       5   9296                                       s_barrier      8064  1022264 1005392     0     NaN
       5   9560   buffer_load_dword v103, s[24:27], 0 offen lds      4032   874040  857816     0     NaN
       5   9292                              s_waitcnt vmcnt(0)      4032   730612  730612     0     NaN
       5   9536   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   575732  559340 30756     NaN
       5   9376 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   415908  399728 31432     NaN
       5   9516   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   365136  348924 30236     NaN
       5   9476   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   335952  319772     0     NaN
       5   9456   buffer_load_dword v103, s[28:31], 0 offen lds      4032   330364  313920     0     NaN
       5   9496   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   292644  276420 28368     NaN
       5   9316 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   270764  254576     0     NaN
       5   9356 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   266296  250108 31108     NaN
       5   9336 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   213388  197140 30720     NaN
 CodeObj  Vaddr                                   Instruction  Hitcount  Latency   Stall  Idle  Source
       5   9296                                     s_barrier      8064  1022264 1005392     0     NaN
       5   9548                    s_add_i32 m0, s15, 0x10000      4032    20144     312     0     NaN
       5   9544                  v_add_u32_e32 v103, s14, v84      4032    19404    3184     0     NaN
       5   9536 buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   575732  559340 30756     NaN
       5   9532                   v_add_u32_e32 v103, s6, v96      4032    21240    3612     0     NaN
       5   9524                     s_add_i32 m0, s19, 0x3000      4032    16896     592     0     NaN
       5   9516 buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   365136  348924 30236     NaN
       5   9512                   v_add_u32_e32 v103, s6, v98      4032    22880    4732     0     NaN
       5   9504                     s_add_i32 m0, s19, 0x2000      4032    17104     644     0     NaN
       5   9276                         s_xor_b32 s14, s18, 1      4032    17196     488     0     NaN
       5   9492                  v_add_u32_e32 v103, s6, v100      4032    26248    6232     0     NaN
       5   9484                     s_add_i32 m0, s19, 0x1000      4032    16996     400     0     NaN
GPU:0
Name:gfx950
Counter_Name        :	SQ_LDS_BANK_CONFLICT
Description         :	The number of cycles LDS (local data store) is stalled by bank conflicts. This value is returned on a per-SE (aggregate of values in SIMDs in the SE) basis.
Block               :	SQ
Dimensions          :	DIMENSION_INSTANCE[0:0] DIMENSION_SHADER_ENGINE[0:3] DIMENSION_XCC[0:7]


Counter_Name        :	SQ_WAIT_INST_LDS
Description         :	Number of wave-cycles spent waiting for LDS instruction issue. In units of 4 cycles. (per-simd, nondeterministic)
Block               :	SQ
Dimensions          :	DIMENSION_INSTANCE[0:0] DIMENSION_SHADER_ENGINE[0:3] DIMENSION_XCC[0:7]


Counter_Name        :	SQ_INSTS_MFMA
Description         :	Total number of MFMA (Matrix-Fused-Multiply-Add) instructions issued. This value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on MFMA instructions.
Block               :	SQ
Dimensions          :	DIMENSION_INSTANCE[0:0] DIMENSION_SHADER_ENGINE[0:3] DIMENSION_XCC[0:7]


Counter_Name        :	SQ_WAIT_ANY
Description         :	Number of wave-cycles spent waiting for anything (per-simd, nondeterministic). Units in quad-cycles(4 cycles)
Block               :	SQ
Dimensions          :	DIMENSION_INSTANCE[0:0] DIMENSION_SHADER_ENGINE[0:3] DIMENSION_XCC[0:7]
stderr:
[empty]<\observation|>

<|thought|>M0 trace 热点集中在 direct-to-LDS load、vmcnt 等待和 barrier，支持先增加 tile 复用、再做计算/搬运错峰，而不是盲改 MFMA。CK 还需设置构建期 FP8 模式，让内部向量 typedef 同样选择 OCP 格式；这属于适配构建，不改变算法。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
grep -R -n -E 'using f8_t|typedef.*f8_t|CK_USE_FP8|CK_USE_FNUZ' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck | head -55
grep -n -B8 -A12 'f8x32_t' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_xdlops.hpp | head -70
grep -nE 'error:|defined' mxfp8_8192/artifacts/build_ck.log | head -15
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/base" python bench.py --variants Torch,M0 --output results/M0_torch.json > artifacts/bench_M0_torch.log 2>&1
tail -10 artifacts/bench_M0_torch.log
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M1" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-M1" python bench.py --variants M1 --output results/M1_initial.json > artifacts/bench_M1.log 2>&1
tail -5 artifacts/bench_M1.log
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M2" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-M2" python bench.py --variants M2 --output results/M2_initial.json > artifacts/bench_M2.log 2>&1
tail -5 artifacts/bench_M2.log
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/config.h.in:130:#ifndef CK_USE_FNUZ_FP8
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/config.h.in:131:#cmakedefine CK_USE_FNUZ_FP8 @CK_USE_FNUZ_FP8@
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/config.h.in:134:#ifndef CK_USE_FP8_ON_UNSUPPORTED_ARCH
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/config.h.in:135:#cmakedefine CK_USE_FP8_ON_UNSUPPORTED_ARCH @CK_USE_FP8_ON_UNSUPPORTED_ARCH@
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_ck_fp8.hpp:13:#ifndef CK_USE_FNUZ_FP8
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_ck_fp8.hpp:14:#define CK_USE_FNUZ_FP8 0
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_ck_fp8.hpp:488:#if CK_USE_FNUZ_FP8
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_ck_fp8.hpp:1862:using f8_t  = f8_ocp_t;
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_ck_fp8.hpp:1867:using f8_t  = f8_fnuz_t;
504-///
505-/// @note Calls scaled version of the instruction as the original instruction is not supported in
506-/// the backend. That is the intended use. There is a backend optimization to select the unscaled
507-/// operation if the scale is 0.
508-template <>
509-struct intrin_mfma_f32_32x32x64f8f6f4<32, 32>
510-{
511-    template <class FloatC>
512:    __device__ static void Run(const f8x32_t& reg_a, const f8x32_t& reg_b, FloatC& reg_c)
513-    {
514-#if defined(__gfx950__)
515-        reg_c.template AsType<float16_t>()(Number<0>{}) =
516-            __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(
517-                reg_a,
518-                reg_b,
519-                reg_c.template AsType<float16_t>()[Number<0>{}],
520-                0, // cbsz  {0 FP8 E4M3; 1 FP8 E5M2; 2 FP6 E2M3; 3 FP6 E3M2; 4 FP4 E2M1}
521-                0, // blgp
522-                0,
523-                0,
524-                0,
--
526-#else
527-        ignore = reg_a;
528-        ignore = reg_b;
529-        ignore = reg_c;
530-#endif
531-    }
532-
533-    template <class FloatC>
534:    __device__ static void Run(const bf8x32_t& reg_a, const bf8x32_t& reg_b, FloatC& reg_c)
535-    {
536-#if defined(__gfx950__)
537-        reg_c.template AsType<float16_t>()(Number<0>{}) =
538-            __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(
539-                reg_a,
540-                reg_b,
541-                reg_c.template AsType<float16_t>()[Number<0>{}],
542-                1, // cbsz  {0 FP8 E4M3; 1 FP8 E5M2; 2 FP6 E2M3; 3 FP6 E3M2; 4 FP4 E2M1}
543-                1, // blgp
544-                0,
545-                0,
546-                0,
--
548-#else
549-        ignore = reg_a;
550-        ignore = reg_b;
551-        ignore = reg_c;
552-#endif
553-    }
554-
555-    template <class FloatC>
556:    __device__ static void Run(const bf8x32_t& reg_a, const f8x32_t& reg_b, FloatC& reg_c)
557-    {
558-#if defined(__gfx950__)
559-        reg_c.template AsType<float16_t>()(Number<0>{}) =
560-            __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(
561-                reg_a,
562-                reg_b,
563-                reg_c.template AsType<float16_t>()[Number<0>{}],
564-                1, // cbsz  {0 FP8 E4M3; 1 FP8 E5M2; 2 FP6 E2M3; 3 FP6 E3M2; 4 FP4 E2M1}
565-                0, // blgp
566-                0,
567-                0,
568-                0,
--
570-#else
571-        ignore = reg_a;
572-        ignore = reg_b;
573-        ignore = reg_c;
7:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
73:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
139:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
205:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
271:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
337:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
403:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
469:/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/warp/xdlops_gemm.hpp:1008:9: error: no matching function for call to 'Run'
ready Torch {'nrmse': 0.003304682672023773, 'max_abs': 15.621826171875, 'max_over_rms': 0.040462467819452286, 'finite': True, 'pass': False}
ready M0 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
Torch {'us': 797.8240251541138, 'tflops': 1378.1380268206512, 'p10_us': 795.8583235740662, 'p90_us': 800.0346183776855}
M0 {'us': 672.9732155799866, 'tflops': 1633.8118699544543, 'p10_us': 670.8747029304504, 'p90_us': 675.222384929657}
[flydsl.compile] dump 19_gpu_module_to_binary -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M1/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0/19_gpu_module_to_binary.mlir
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M1/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M1/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0/21_final_isa.s
ready M1 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
M1 {'us': 554.1898608207703, 'tflops': 1983.998094349098, 'p10_us': 551.6040205955505, 'p90_us': 557.5765609741211}
[flydsl.compile] dump 19_gpu_module_to_binary -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M2/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/19_gpu_module_to_binary.mlir
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M2/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M2/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/21_final_isa.s
ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
M2 {'us': 390.30876755714417, 'tflops': 2817.0303082290434, 'p10_us': 389.8813724517822, 'p90_us': 390.6381070613861}
stderr:
[empty]<\observation|>

<|thought|>首轮 8192³ 实测：M0 约 1634 TFLOPS；增大 tile 的 M1 约 1984 TFLOPS；HTI 错峰流水 M2 约 2817 TFLOPS，三者均通过原误差门限。接下来补齐 CK、画阶段图，并对 M2 采 trace/PMC，寻找可单独验证的 scale 预取或调度改进。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
sed -n '1840,1880p' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck/utility/amd_ck_fp8.hpp
grep -R -n 'CK_USE_OCP_FP8' /home/yuxu/aiter/3rdparty/composable_kernel/include/ck/config* /opt/rocm/include/ck/config* 2>/dev/null
grep -n 'scale_chunk\|SCALE_CHUNK\|SCALE_BUFFERS\|sched_barrier\|def consume\|def compute' mxfp8_8192/kernels/scaled_gemm_gfx950.py | tail -100
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M2" rocprofv3 --att --att-library-path /home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/build/lib --att-shader-engine-mask 1 --att-target-cu 1 --att-simd-select 15 --kernel-include-regex hgemm_mxfp8 --kernel-iteration-range 5 --output-format csv --output-directory profiles/att-M2 -- python bench.py --variants M2 --probe --no-check > artifacts/att_M2.log 2>&1
tail -6 artifacts/att_M2.log
for v in M0 M1 M2; do
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/$v" rocprofv3 --pmc SQ_LDS_BANK_CONFLICT SQ_INSTS_MFMA SQ_WAIT_INST_LDS SQ_WAIT_ANY SQ_INSTS_VALU SQ_INSTS_SALU --kernel-include-regex hgemm_mxfp8 --kernel-iteration-range 5-7 --output-format csv --output-directory "profiles/pmc-$v" -- python bench.py --variants "$v" --probe --no-check > "artifacts/pmc_$v.log" 2>&1
tail -3 "artifacts/pmc_$v.log"
done
python - <<'PY'
from pathlib import Path
import pandas as pd,re,json
for v in ['M0','M1','M2']:
    s=next(Path(f'artifacts/ir-{v}').glob('*/*.s')).read_text()
    print(v,re.findall(r'\.(?:vgpr_count|sgpr_count|agpr_count|group_segment_fixed_size|private_segment_fixed_size|sgpr_spill_count|vgpr_spill_count):\s+\d+',s))
    paths=list(Path(f'profiles/att-{v}').glob('stats*.csv'))
    if paths:
        df=pd.read_csv(paths[0]); print(df.sort_values('Stall',ascending=False).head(8).to_string(index=False))
for p in Path('profiles').glob('pmc-*/**/*counter_collection.csv'):
    df=pd.read_csv(p); print(str(p),df.columns.tolist());print(df.head(8).to_string(index=False))
PY
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
#endif // #ifndef CK_CODE_GEN_RTC
#endif // #if defined(__gfx950__)
        }
#if defined(__gfx950__)
        return cast_to_f8_from_bf16<interp,
                                    sat == ck_saturation_t::CK_SATFINITE,
                                    stochastic_rounding>(x, rng);
#else
        ignore                 = rng;
        const uint32_t x0_bits = static_cast<uint32_t>(bit_cast<uint16_t>(x[0]));
        const uint32_t x1_bits = static_cast<uint32_t>(bit_cast<uint16_t>(x[1]));
        return cvt_float_to_fp8<interp, ck_saturation_t::CK_SATFINITE, stochastic_rounding>(
            float2_t{bit_cast<float>(x0_bits << 16),
                     bit_cast<float>(x1_bits << 16)}); // convert values to float
#endif // defined(__gfx950__)
    }
#endif // CK_WORKAROUND_BF16_TO_FP8_CONVERSION
}

} // namespace fp8_impl

#if CK_USE_OCP_FP8
using f8_t  = f8_ocp_t;
using bf8_t = bf8_ocp_t;
#define CK_FP8_TYPE_FNUZ 0
#define CK_FP8_TYPE_OCP 1
#else
using f8_t  = f8_fnuz_t;
using bf8_t = bf8_fnuz_t;
#define CK_FP8_TYPE_FNUZ 1
#define CK_FP8_TYPE_OCP 0
#endif

} // namespace ck
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/config.h.in:126:#ifndef CK_USE_OCP_FP8
/home/yuxu/aiter/3rdparty/composable_kernel/include/ck/config.h.in:127:#cmakedefine CK_USE_OCP_FP8 @CK_USE_OCP_FP8@
/opt/rocm/include/ck/config.h:126:#ifndef CK_USE_OCP_FP8
/opt/rocm/include/ck/config.h:127:#define CK_USE_OCP_FP8 ON
/opt/rocm/include/ck/config.h.in:126:#ifndef CK_USE_OCP_FP8
/opt/rocm/include/ck/config.h.in:127:#cmakedefine CK_USE_OCP_FP8 @CK_USE_OCP_FP8@
35:MXFP8_HTI_SCALE_CHUNK_TILES = 4
36:MXFP8_HTI_SCALE_BUFFERS = 2
124:        rocdl.sched_barrier(0)
126:        rocdl.sched_barrier(0)
129:def async_load_mxfp8_scale_chunk(
225:            smem_bytes += 2 * MXFP8_HTI_SCALE_BUFFERS * (
226:                mxfp8_scale_stage_bytes(block_m // 2, block_k * MXFP8_HTI_SCALE_CHUNK_TILES, block_threads)
227:                + mxfp8_scale_stage_bytes(block_n // 2, block_k * MXFP8_HTI_SCALE_CHUNK_TILES, block_threads)
726:    def compute_stage(read_stage, k_tile):
730:        def compute_k_chunk(block_k_iter):
786:    rocdl.sched_barrier(0)
798:        rocdl.sched_barrier(0)
951:    use_scale_chunk = use_lds_scale and block_k == 128
952:    scale_chunk_tiles = MXFP8_HTI_SCALE_CHUNK_TILES if const_expr(use_scale_chunk) else 1
955:        scale_k = block_k * scale_chunk_tiles // MXFP8_BLOCK_SIZE
956:        scale_stages = MXFP8_HTI_SCALE_BUFFERS if const_expr(use_scale_chunk) else stages
957:        scale_a_stage_bytes = mxfp8_scale_stage_bytes(block_m // 2, block_k * scale_chunk_tiles, block_threads)
958:        scale_b_stage_bytes = mxfp8_scale_stage_bytes(block_n // 2, block_k * scale_chunk_tiles, block_threads)
967:        if const_expr(not use_scale_chunk):
1047:        if const_expr(use_lds_scale and not use_scale_chunk):
1061:        if const_expr(use_lds_scale and not use_scale_chunk):
1068:    def issue_scale_chunk(k_tile):
1072:            slot = (k_tile // scale_chunk_tiles) % MXFP8_HTI_SCALE_BUFFERS
1073:            async_load_mxfp8_scale_chunk(
1077:                block_k * scale_chunk_tiles, param,
1079:            async_load_mxfp8_scale_chunk(
1083:                block_k * scale_chunk_tiles, param,
1086:    def prefetch_scale_chunk(k_tile):
1087:        if const_expr(use_scale_chunk):
1088:            if k_tile % scale_chunk_tiles == 0:
1091:                rocdl.sched_barrier(0)
1095:                issue_scale_chunk(k_tile + scale_chunk_tiles)
1101:                rocdl.sched_barrier(0)
1119:        if const_expr(use_scale_chunk):
1120:            slot = k_tile // scale_chunk_tiles % MXFP8_HTI_SCALE_BUFFERS
1122:            scale_offset = k_tile % scale_chunk_tiles * (block_k // MXFP8_BLOCK_SIZE)
1168:    def consume(frag_C, frag_A, frag_B, m_part, n_part, k_tile, emit_sched_barrier):
1172:        if const_expr(emit_sched_barrier):
1173:            rocdl.sched_barrier(0)
1205:        if const_expr(emit_sched_barrier):
1206:            rocdl.sched_barrier(0)
1268:    if const_expr(use_scale_chunk):
1271:        issue_scale_chunk(0)
1278:    rocdl.sched_barrier(0)
1281:    rocdl.sched_barrier(0)
1283:    rocdl.sched_barrier(0)
1287:    rocdl.sched_barrier(0)
1292:        prefetch_scale_chunk(k_tile)
1338:    prefetch_scale_chunk(k_tile)
1374:    rocdl.sched_barrier(0)
1384:    rocdl.sched_barrier(0)
1386:    rocdl.sched_barrier(0)
1393:    rocdl.sched_barrier(0)
ready M2 None
E20260913 07:19:00.167337 133614704522944 output_stream.cpp:111] Opened result file: profiles/att-M2/mi355-gpu-45/823616_2913_shader_engine_0_11.att
W20260913 07:19:00.437933 133621875417600 simple_timer.cpp:55] [rocprofv3] 'python bench.py --variants M2 --probe --no-check' ::     4.544518 sec
E20260913 07:19:00.523974 133621875417600 output_stream.cpp:111] Opened result file: profiles/att-M2/mi355-gpu-45/823616_agent_info.csv
W20260913 07:19:01.360752 133621875417600 simple_timer.cpp:55] [rocprofv3] output generation ::     0.838708 sec
W20260913 07:19:01.361228 133621875417600 simple_timer.cpp:55] [rocprofv3] tool finalization ::     0.839194 sec
E20260913 07:19:04.825515 130285554524672 output_stream.cpp:111] Opened result file: profiles/pmc-M0/mi355-gpu-45/823707_agent_info.csv
W20260913 07:19:04.828302 130285554524672 simple_timer.cpp:55] [rocprofv3] output generation ::     0.077072 sec
W20260913 07:19:04.828847 130285554524672 simple_timer.cpp:55] [rocprofv3] tool finalization ::     0.077623 sec
E20260913 07:19:09.401042 131499787973120 output_stream.cpp:111] Opened result file: profiles/pmc-M1/mi355-gpu-45/823786_agent_info.csv
W20260913 07:19:09.403960 131499787973120 simple_timer.cpp:55] [rocprofv3] output generation ::     0.064146 sec
W20260913 07:19:09.404326 131499787973120 simple_timer.cpp:55] [rocprofv3] tool finalization ::     0.064518 sec
E20260913 07:19:12.851334 134969199833600 output_stream.cpp:111] Opened result file: profiles/pmc-M2/mi355-gpu-45/823877_agent_info.csv
W20260913 07:19:12.854527 134969199833600 simple_timer.cpp:55] [rocprofv3] output generation ::     0.065608 sec
W20260913 07:19:12.855076 134969199833600 simple_timer.cpp:55] [rocprofv3] tool finalization ::     0.066163 sec
M0 ['.agpr_count:     0', '.group_segment_fixed_size: 69632', '.private_segment_fixed_size: 0', '.sgpr_count:     42', '.sgpr_spill_count: 0', '.vgpr_count:     162', '.vgpr_spill_count: 0']
 CodeObj  Vaddr                                     Instruction  Hitcount  Latency   Stall  Idle  Source
       5   9296                                       s_barrier      8064  1022264 1005392     0     NaN
       5   9560   buffer_load_dword v103, s[24:27], 0 offen lds      4032   874040  857816     0     NaN
       5   9292                              s_waitcnt vmcnt(0)      4032   730612  730612     0     NaN
       5   9536   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   575732  559340 30756     NaN
       5   9376 buffer_load_dwordx4 v103, s[20:23], 0 offen lds      4032   415908  399728 31432     NaN
       5   9516   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   365136  348924 30236     NaN
       5   9476   buffer_load_dwordx4 v103, s[0:3], 0 offen lds      4032   335952  319772     0     NaN
       5   9456   buffer_load_dword v103, s[28:31], 0 offen lds      4032   330364  313920     0     NaN
M1 ['.agpr_count:     128', '.group_segment_fixed_size: 139264', '.private_segment_fixed_size: 100', '.sgpr_count:     42', '.sgpr_spill_count: 0', '.vgpr_count:     256', '.vgpr_spill_count: 36']
M2 ['.agpr_count:     0', '.group_segment_fixed_size: 147456', '.private_segment_fixed_size: 0', '.sgpr_count:     60', '.sgpr_spill_count: 0', '.vgpr_count:     256', '.vgpr_spill_count: 0']
 CodeObj  Vaddr Instruction  Hitcount  Latency  Stall  Idle  Source
       5  11016   s_barrier      1984   193000 188208     0     NaN
       5  10540   s_barrier      1984   116396 111552     0     NaN
       5   9344   s_barrier      1984   105440 101156     0     NaN
       5   9996   s_barrier      1984    98392  93584     0     NaN
       5   9444   s_barrier      1984    91840  87008     0     NaN
       5  11392   s_barrier       512    70748  69636  3924     NaN
       5  11180   s_barrier       512    54264  53240     0     NaN
       5  11276   s_barrier      1024    50572  48524     0     NaN
profiles/pmc-M0/mi355-gpu-45/823707_counter_collection.csv ['Correlation_Id', 'Dispatch_Id', 'Agent_Id', 'Queue_Id', 'Process_Id', 'Thread_Id', 'Grid_Size', 'Kernel_Id', 'Kernel_Name', 'Workgroup_Size', 'LDS_Block_Size', 'Scratch_Size', 'VGPR_Count', 'Accum_VGPR_Count', 'SGPR_Count', 'Counter_Name', 'Counter_Value', 'Start_Timestamp', 'End_Timestamp']
 Correlation_Id  Dispatch_Id Agent_Id  Queue_Id  Process_Id  Thread_Id  Grid_Size  Kernel_Id                                               Kernel_Name  Workgroup_Size  LDS_Block_Size  Scratch_Size  VGPR_Count  Accum_VGPR_Count  SGPR_Count         Counter_Name  Counter_Value  Start_Timestamp    End_Timestamp
             12           12  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112        SQ_INSTS_MFMA     16777216.0 3942958416127625 3942958416926274
             12           12  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112        SQ_INSTS_SALU     36405248.0 3942958416127625 3942958416926274
             12           12  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112        SQ_INSTS_VALU     52248576.0 3942958416127625 3942958416926274
             12           12  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112 SQ_LDS_BANK_CONFLICT      2097152.0 3942958416127625 3942958416926274
             12           12  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112          SQ_WAIT_ANY    192163395.0 3942958416127625 3942958416926274
             12           12  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112     SQ_WAIT_INST_LDS     18718591.0 3942958416127625 3942958416926274
             13           13  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112        SQ_INSTS_MFMA     16777216.0 3942958421833528 3942958422579736
             13           13  Agent 5         1      823707     823707    1048576        465 hgemm_mxfp8_t128x128x128x2_ks1_w2x2x1_gm0_bias0_lnt_pft_0             256           69632             0          88                 0         112        SQ_INSTS_SALU     36405248.0 3942958421833528 3942958422579736
profiles/pmc-M1/mi355-gpu-45/823786_counter_collection.csv ['Correlation_Id', 'Dispatch_Id', 'Agent_Id', 'Queue_Id', 'Process_Id', 'Thread_Id', 'Grid_Size', 'Kernel_Id', 'Kernel_Name', 'Workgroup_Size', 'LDS_Block_Size', 'Scratch_Size', 'VGPR_Count', 'Accum_VGPR_Count', 'SGPR_Count', 'Counter_Name', 'Counter_Value', 'Start_Timestamp', 'End_Timestamp']
 Correlation_Id  Dispatch_Id Agent_Id  Queue_Id  Process_Id  Thread_Id  Grid_Size  Kernel_Id                                               Kernel_Name  Workgroup_Size  LDS_Block_Size  Scratch_Size  VGPR_Count  Accum_VGPR_Count  SGPR_Count         Counter_Name  Counter_Value  Start_Timestamp    End_Timestamp
             12           12  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112        SQ_INSTS_MFMA     16777216.0 3942963097019241 3942963097663929
             12           12  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112        SQ_INSTS_SALU     18948096.0 3942963097019241 3942963097663929
             12           12  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112        SQ_INSTS_VALU     57884672.0 3942963097019241 3942963097663929
             12           12  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112 SQ_LDS_BANK_CONFLICT      2097152.0 3942963097019241 3942963097663929
             12           12  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112          SQ_WAIT_ANY    192198431.0 3942963097019241 3942963097663929
             12           12  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112     SQ_WAIT_INST_LDS     10353190.0 3942963097019241 3942963097663929
             13           13  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112        SQ_INSTS_MFMA     16777216.0 3942963100443840 3942963101070047
             13           13  Agent 5         1      823786     823786     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_pft_0             512          139264           100         128                 0         112        SQ_INSTS_SALU     18948096.0 3942963100443840 3942963101070047
profiles/pmc-M2/mi355-gpu-45/823877_counter_collection.csv ['Correlation_Id', 'Dispatch_Id', 'Agent_Id', 'Queue_Id', 'Process_Id', 'Thread_Id', 'Grid_Size', 'Kernel_Id', 'Kernel_Name', 'Workgroup_Size', 'LDS_Block_Size', 'Scratch_Size', 'VGPR_Count', 'Accum_VGPR_Count', 'SGPR_Count', 'Counter_Name', 'Counter_Value', 'Start_Timestamp', 'End_Timestamp']
 Correlation_Id  Dispatch_Id Agent_Id  Queue_Id  Process_Id  Thread_Id  Grid_Size  Kernel_Id                                                Kernel_Name  Workgroup_Size  LDS_Block_Size  Scratch_Size  VGPR_Count  Accum_VGPR_Count  SGPR_Count         Counter_Name  Counter_Value  Start_Timestamp    End_Timestamp
             11           11  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112        SQ_INSTS_MFMA     16777216.0 3942966469569323 3942966470043009
             11           11  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112        SQ_INSTS_SALU     12222464.0 3942966469569323 3942966470043009
             11           11  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112        SQ_INSTS_VALU     30998528.0 3942966469569323 3942966470043009
             11           11  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112 SQ_LDS_BANK_CONFLICT     14680064.0 3942966469569323 3942966470043009
             11           11  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112          SQ_WAIT_ANY     93015768.0 3942966469569323 3942966470043009
             11           11  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112     SQ_WAIT_INST_LDS     43881702.0 3942966469569323 3942966470043009
             12           12  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112        SQ_INSTS_MFMA     16777216.0 3942966472989001 3942966473395806
             12           12  Agent 5         1      823877     823877     524288        465 hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0             512          147456             0         128                 0         112        SQ_INSTS_SALU     12222464.0 3942966472989001 3942966473395806
stderr:
[empty]<\observation|>

<|thought|>ASM/PMC 给出明确新线索：M1 有寄存器 spill，HTI 的 M2 消除了 spill，但 LDS bank-conflict 从约 210 万升到 1468 万。M2 的 scale 按四个 K-tile 成块存 LDS，行跨度增大可能造成冲突；下一阶段只改 scale chunk 长度做消融，不删除同步。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
sed -i 's/-std=c++17 /-std=c++17 -DCK_USE_OCP_FP8=1 -DCK_USE_FNUZ_FP8=0 /' mxfp8_8192/build_ck.sh
mxfp8_8192/build_ck.sh > mxfp8_8192/artifacts/build_ck.log 2>&1
tail -10 mxfp8_8192/artifacts/build_ck.log
sed -n '1040,1168p' mxfp8_8192/kernels/scaled_gemm_gfx950.py
sed -n '1260,1395p' mxfp8_8192/kernels/scaled_gemm_gfx950.py
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/base" python bench.py --variants Torch,CK,M0,M1,M2 --output results/milestones012.json > artifacts/bench012.log 2>&1
tail -12 artifacts/bench012.log
cp kernels/scaled_gemm_gfx950.py kernels/chunk2.py
sed -i 's/MXFP8_HTI_SCALE_CHUNK_TILES = 4/MXFP8_HTI_SCALE_CHUNK_TILES = 2/' kernels/chunk2.py
cp kernels/scaled_gemm_gfx950.py kernels/chunk8.py
sed -i 's/MXFP8_HTI_SCALE_CHUNK_TILES = 4/MXFP8_HTI_SCALE_CHUNK_TILES = 8/' kernels/chunk8.py
python - <<'PY'
from pathlib import Path
p=Path('bench.py');s=p.read_text().replace("else:\n        cfg=CONFIGS[name]",'''else:
        kernel = scaled_gemm
        if name.startswith('chunk'):
            import importlib
            kernel = importlib.import_module('kernels.'+name).scaled_gemm
        cfg=CONFIGS[name]''').replace("CONFIGS[name] if config is None else config","CONFIGS.get(name,CONFIGS['M2']) if config is None else config").replace("return scaled_gemm(a,bt,sa,sb,out=c,user_kwargs=cfg)","return kernel(a,bt,sa,sb,out=c,user_kwargs=cfg)")
p.write_text(s)
PY
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/chunk2" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-chunk2" python bench.py --variants chunk2 --output results/chunk2.json > artifacts/bench_chunk2.log 2>&1
tail -4 artifacts/bench_chunk2.log
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/chunk8" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-chunk8" python bench.py --variants chunk8 --output results/chunk8.json > artifacts/bench_chunk8.log 2>&1
tail -4 artifacts/bench_chunk8.log
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
    def async_load_a_to_lds(m_part, k_tile, stage):
        async_load_operand(
            a_load_operand,
            lds_base=half_a_base(stage, m_part),
            global_outer_offset=block_m_offset + m_part * half_block_m,
            k_tile=k_tile,
        )
        if const_expr(use_lds_scale and not use_scale_chunk):
            async_load_mxfp8_scales(
                scale_a_buf, smem_sa + (stage * 2 + m_part) * scale_a_stage_bytes,
                tid, block_m_offset + m_part * half_block_m, m,
                ks_begin + k_tile * block_k, half_block_m, param,
            )

    def async_load_b_to_lds(n_part, k_tile, stage):
        async_load_operand(
            b_load_operand,
            lds_base=half_b_base(stage, n_part),
            global_outer_offset=block_n_offset + n_part * half_block_n,
            k_tile=k_tile,
        )
        if const_expr(use_lds_scale and not use_scale_chunk):
            async_load_mxfp8_scales(
                scale_b_buf, smem_sb + (stage * 2 + n_part) * scale_b_stage_bytes,
                tid, block_n_offset + n_part * half_block_n, n,
                ks_begin + k_tile * block_k, half_block_n, param,
            )

    def issue_scale_chunk(k_tile):
        # A chunk's scales are shared by all M/N waves. Alternate slots so
        # the next chunk's DMA can overlap computation on the current one.
        for part in range_constexpr(2):
            slot = (k_tile // scale_chunk_tiles) % MXFP8_HTI_SCALE_BUFFERS
            async_load_mxfp8_scale_chunk(
                scale_a_buf, smem_sa + (slot * 2 + part) * scale_a_stage_bytes,
                tid, block_m_offset + part * half_block_m, m,
                ks_begin + k_tile * block_k, ks_end, half_block_m,
                block_k * scale_chunk_tiles, param,
            )
            async_load_mxfp8_scale_chunk(
                scale_b_buf, smem_sb + (slot * 2 + part) * scale_b_stage_bytes,
                tid, block_n_offset + part * half_block_n, n,
                ks_begin + k_tile * block_k, ks_end, half_block_n,
                block_k * scale_chunk_tiles, param,
            )

    def prefetch_scale_chunk(k_tile):
        if const_expr(use_scale_chunk):
            if k_tile % scale_chunk_tiles == 0:
                # Balance HTI's staggered M-wave groups before reusing the
                # other slot, and wait for this chunk's earlier DMA to finish.
                rocdl.sched_barrier(0)
                if wid // n_waves == 0:
                    rocdl.s_barrier()
                wait_vmcnt_and_barrier(0)
                issue_scale_chunk(k_tile + scale_chunk_tiles)
                # No VMEM wait here: upcoming AB waits also retire these
                # older loads; the next chunk boundary fences them explicitly.
                # Restore the stagger needed by the original AB pipeline.
                if wid // n_waves == 1:
                    rocdl.s_barrier()
                rocdl.sched_barrier(0)

    def make_gC(m_part, n_part):
        return fx.flat_divide(out_buf, (half_block_m, half_block_n))[None, None, bid_m * 2 + m_part, bid_n * 2 + n_part]

    row_coords = fx.make_view(0, fx.make_layout((half_block_m, half_block_n), (1, 0)))
    col_coords = fx.make_view(0, fx.make_layout((half_block_m, half_block_n), (0, 1)))
    thr_mma_cRow = thr_mma.partition_C(row_coords)
    thr_mma_cCol = thr_mma.partition_C(col_coords)

    def make_c_fragment(m_part, n_part):
        gC = make_gC(m_part, n_part)
        return thr_mma.make_fragment_C(gC)

    def load_scale_fragment(smem, rows, wave_idx, waves, stage_bytes, part, stage, k_tile):
        # Load alongside the FP8 fragment, BEFORE any DMA can reuse this
        # half-stage. Both consumers of the A/B fragment reuse these scales.
        scale_layout = fx.make_layout((rows, scale_k), (scale_k, 1))
        if const_expr(use_scale_chunk):
            slot = k_tile // scale_chunk_tiles % MXFP8_HTI_SCALE_BUFFERS
            src = fx.make_view(smem + (slot * 2 + part) * stage_bytes, scale_layout)
            scale_offset = k_tile % scale_chunk_tiles * (block_k // MXFP8_BLOCK_SIZE)
        else:
            src = fx.make_view(smem + (stage * 2 + part) * stage_bytes, scale_layout)
            scale_offset = 0
        frag = fx.make_rmem_tensor((rows // waves // param.mma_m, block_k // param.mma_k), fx.Int32)
        for ki in range_constexpr(block_k // param.mma_k):
            for ri in range_constexpr(rows // waves // param.mma_m):
                row = (ri * waves + wave_idx) * param.mma_m + tid % GFX950_WAVE_SIZE % param.mma_m
                sk = ki * (param.mma_k // MXFP8_BLOCK_SIZE) + tid % GFX950_WAVE_SIZE // param.mma_m
                frag[ri, ki] = src[row, scale_offset + sk].to(fx.Int32)
        return frag

    def load_a_fragment(m_part, read_stage, k_tile):
        sA = fx.make_view(half_a_base(read_stage, m_part), a_lds_layout)
        frag_A = thr_mma.make_fragment_A(sA)
        frag_A_retile = thr_copy_A.retile(frag_A)
        thr_sA_s2r = thr_copy_A.partition_S(sA)
        for block_k_iter in range_constexpr(block_k // param.mma_k):
            fx.copy(
                a_s2r_copy_atom,
                thr_sA_s2r[None, None, block_k_iter],
                frag_A_retile[None, None, block_k_iter],
            )
        if const_expr(use_lds_scale):
            return frag_A, load_scale_fragment(
                smem_sa, half_block_m, wid // n_waves, param.m_waves, scale_a_stage_bytes, m_part, read_stage, k_tile,
            )
        return frag_A

    def load_b_fragment(n_part, read_stage, k_tile):
        sB = fx.make_view(half_b_base(read_stage, n_part), b_lds_layout)
        frag_B = thr_mma.make_fragment_B(sB)
        frag_B_retile = thr_copy_B.retile(frag_B)
        thr_sB_s2r = thr_copy_B.partition_S(sB)
        for block_k_iter in range_constexpr(block_k // param.mma_k):
            fx.copy(
                b_s2r_copy_atom,
                thr_sB_s2r[None, None, block_k_iter],
                frag_B_retile[None, None, block_k_iter],
            )
        if const_expr(use_lds_scale):
            return frag_B, load_scale_fragment(
                smem_sb, half_block_n, wid % n_waves, n_waves, scale_b_stage_bytes, n_part, read_stage, k_tile,
            )
        return frag_B

    def consume(frag_C, frag_A, frag_B, m_part, n_part, k_tile, emit_sched_barrier):
    # PTPC must not seed acc with bias; scale happens in store_half_tile_to_lds.
    c00.fill(0.0)
    c01.fill(0.0)
    c10.fill(0.0)
    c11.fill(0.0)
    if const_expr(is_split_k):
        splitk_protocol.zero_c()

    if const_expr(use_scale_chunk):
        # Prime the first slot while all waves are aligned, before the
        # AB prologue establishes the staggered barrier schedule.
        issue_scale_chunk(0)
        wait_vmcnt_and_barrier(0)

    async_load_b_to_lds(0, 0, 0)
    async_load_a_to_lds(0, 0, 0)
    async_load_b_to_lds(1, 0, 0)
    async_load_a_to_lds(1, 0, 0)
    rocdl.sched_barrier(0)
    if wid // n_waves == 1:
        rocdl.s_barrier()
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    async_load_b_to_lds(0, 1, 1)
    async_load_a_to_lds(0, 1, 1)
    async_load_b_to_lds(1, 1, 1)
    rocdl.sched_barrier(0)
    wait_vmcnt_and_barrier(half_ldg_b_iters + half_ldg_a_iters)

    main_loop_end = k_tiles - 2
    for k_tile in range(0, main_loop_end, 2):
        prefetch_scale_chunk(k_tile)
        next_k_tile = k_tile + 2
        # 0
        b0 = load_b_fragment(0, 0, k_tile)
        a0 = load_a_fragment(0, 0, k_tile)
        async_load_a_to_lds(1, k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c00, a0, b0, 0, 0, k_tile, True)
        rocdl.s_barrier()
        b1 = load_b_fragment(1, 0, k_tile)
        async_load_b_to_lds(0, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c01, a0, b1, 0, 1, k_tile, True)
        rocdl.s_barrier()
        a1 = load_a_fragment(1, 0, k_tile)
        async_load_a_to_lds(0, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c10, a1, b0, 1, 0, k_tile, True)
        rocdl.s_barrier()
        b0 = load_b_fragment(0, 1, k_tile + 1)
        async_load_b_to_lds(1, next_k_tile, 0)
        wait_vmcnt_and_barrier(2 * half_ldg_b_iters + half_ldg_a_iters)
        consume(c11, a1, b1, 1, 1, k_tile, True)
        rocdl.s_barrier()
        # 1
        a0 = load_a_fragment(0, 1, k_tile + 1)
        async_load_a_to_lds(1, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c00, a0, b0, 0, 0, k_tile + 1, True)
        rocdl.s_barrier()
        b1 = load_b_fragment(1, 1, k_tile + 1)
        async_load_b_to_lds(0, next_k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c01, a0, b1, 0, 1, k_tile + 1, True)
        rocdl.s_barrier()
        a1 = load_a_fragment(1, 1, k_tile + 1)
        async_load_a_to_lds(0, next_k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c10, a1, b0, 1, 0, k_tile + 1, True)
        rocdl.s_barrier()
        async_load_b_to_lds(1, next_k_tile + 1, 1)
        wait_vmcnt_and_barrier(half_ldg_b_iters + half_ldg_a_iters)
        consume(c11, a1, b1, 1, 1, k_tile + 1, True)
        rocdl.s_barrier()

    k_tile = main_loop_end
    prefetch_scale_chunk(k_tile)
    # 0
    if const_expr(is_split_k):
        wait_vmcnt_and_barrier(0)
    b0 = load_b_fragment(0, 0, k_tile)
    a0 = load_a_fragment(0, 0, k_tile)
    async_load_a_to_lds(1, k_tile + 1, 1)
    rocdl.s_barrier()
    consume(c00, a0, b0, 0, 0, k_tile, True)
    rocdl.s_barrier()
    b1 = load_b_fragment(1, 0, k_tile)
    rocdl.s_barrier()
    consume(c01, a0, b1, 0, 1, k_tile, True)
    rocdl.s_barrier()
    a1 = load_a_fragment(1, 0, k_tile)
    rocdl.s_barrier()
    consume(c10, a1, b0, 1, 0, k_tile, True)
    rocdl.s_barrier()
    b0 = load_b_fragment(0, 1, k_tile + 1)
    rocdl.s_barrier()
    consume(c11, a1, b1, 1, 1, k_tile, True)
    wait_vmcnt_and_barrier(0)
    # 1
    a0 = load_a_fragment(0, 1, k_tile + 1)
    rocdl.s_barrier()
    consume(c00, a0, b0, 0, 0, k_tile + 1, True)
    rocdl.s_barrier()
    b1 = load_b_fragment(1, 1, k_tile + 1)
    rocdl.s_barrier()
    consume(c01, a0, b1, 0, 1, k_tile + 1, True)
    rocdl.s_barrier()
    a1 = load_a_fragment(1, 1, k_tile + 1)
    rocdl.s_barrier()
    # Balance the prologue's staggered M-wave groups before reusing AB
    # storage. Unlike the reference's wave-local C-shuffle, tiled partition_C
    # and the linear global-store mapping exchange data across both M groups.
    rocdl.sched_barrier(0)
    if wid // n_waves == 0:
        rocdl.s_barrier()
    wait_vmcnt_and_barrier(0)

    # Overlap the last two MMA groups with the PTPC epilogue, as in the
    # reference: C00/C01 -> global, then C10, then C11.
    store_half_tile_to_lds(0, 0, c00)
    store_half_tile_to_lds(0, 1, c01)
    consume(c10, a1, b0, 1, 0, k_tile + 1, False)
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    if const_expr(is_split_k):
        splitk_protocol.wait_until_initialized()
    store_half_tile_to_global(0, 0)
    store_half_tile_to_global(0, 1)
    store_half_tile_to_lds(1, 0, c10)
    consume(c11, a1, b1, 1, 1, k_tile + 1, False)
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    store_half_tile_to_global(1, 0)
ready Torch {'nrmse': 0.003304682672023773, 'max_abs': 15.621826171875, 'max_over_rms': 0.040462467819452286, 'finite': True, 'pass': False}
ready CK {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
ready M0 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
ready M1 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
/home/yuxu/pytorch/torch/cuda/graphs.py:630: UserWarning: The CUDA Graph is empty. This usually means that the graph was attempted to be captured on wrong device or stream. (Triggered internally at /home/yuxu/pytorch/aten/src/ATen/hip/HIPGraph.cpp:250.)
  super().capture_end_pre()
Torch {'us': 794.0940856933594, 'tflops': 1384.6112791735084, 'p10_us': 793.5091972351074, 'p90_us': 795.6571936607361}
CK {'us': 0.10187499719904736, 'tflops': 10792752.471224427, 'p10_us': 0.07150000164983794, 'p90_us': 0.12599999899975955}
M0 {'us': 673.3083128929138, 'tflops': 1632.9987417679063, 'p10_us': 671.7111825942993, 'p90_us': 676.5788912773132}
M1 {'us': 556.3538670539856, 'tflops': 1976.2810917413992, 'p10_us': 554.5389294624329, 'p90_us': 557.5941443443298}
M2 {'us': 387.39630579948425, 'tflops': 2838.2088608379904, 'p10_us': 386.7969036102295, 'p90_us': 388.7238025665283}
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-chunk2/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-chunk2/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/21_final_isa.s
ready chunk2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
chunk2 {'us': 434.6168041229248, 'tflops': 2529.841500249539, 'p10_us': 434.274685382843, 'p90_us': 435.05282402038574}
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-chunk8/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-chunk8/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/21_final_isa.s
ready chunk8 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
chunk8 {'us': 390.4576003551483, 'tflops': 2815.9565258197504, 'p10_us': 390.3070628643036, 'p90_us': 390.95518589019775}
stderr:
[empty]<\observation|>

<|thought|>发现 CK Graph 捕获为空：适配器提前缓存了 stream，导致 kernel 没进入捕获流；此前 CK 的超高 TFLOPS 无效，整轮结果已判废，修复后重测。chunk=2 变慢、chunk=8 持平，说明单缩短 chunk 不够；下一步保留四-tile 预取，将 LDS scale 从行交错改成 K-tile 分平面，尝试消除 bank conflict。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
python - <<'PY'
from pathlib import Path
p=Path('mxfp8_8192/bench.py');s=p.read_text().replace('if f(*args)!=0:',"args[-1]=torch.cuda.current_stream().cuda_stream\n            if f(*args)!=0:")
s=s.replace("if name.startswith('chunk'):","if name.startswith('chunk') or name == 'M3':").replace("importlib.import_module('kernels.'+name)","importlib.import_module('kernels.'+('scale_planar' if name=='M3' else name))")
p.write_text(s)
p=Path('mxfp8_8192/results/milestones012.json')
import json
d=json.loads(p.read_text());d['INVALID']='CK graph was empty (captured wrong stream). Do not use this file for reported comparisons.';p.write_text(json.dumps(d,indent=2))
s=Path('mxfp8_8192/kernels/scaled_gemm_gfx950.py').read_text()
# Only change chunk-specific scale producer and consumer; retain all waits.
start=s.index('def async_load_mxfp8_scale_chunk(');end=s.index('\ndef make_scaled_gemm_gfx950_param',start)
part=s[start:end].replace('(word // words_per_row) % rows','word % rows').replace('word % words_per_row * 4','(word // rows) % words_per_row * 4')
s=s[:start]+part+s[end:]
s=s.replace('scale_layout = fx.make_layout((rows, scale_k), (scale_k, 1))','''if const_expr(use_scale_chunk):
            # Each group of four scale bytes (=one K tile) is a plane.
            # DMA writes words in [tile,row] order, keeping 16 MFMA rows
            # consecutive in LDS instead of separated by chunk length.
            scale_layout = fx.make_layout((rows, (4, scale_k // 4)), (4, (1, rows * 4)))
        else:
            scale_layout = fx.make_layout((rows, scale_k), (scale_k, 1))''')
s=s.replace('frag[ri, ki] = src[row, scale_offset + sk].to(fx.Int32)','''if const_expr(use_scale_chunk):
                    flat_sk = scale_offset + sk
                    frag[ri, ki] = src[row, (flat_sk % 4, flat_sk // 4)].to(fx.Int32)
                else:
                    frag[ri, ki] = src[row, scale_offset + sk].to(fx.Int32)''')
Path('mxfp8_8192/kernels/scale_planar.py').write_text(s)
PY
cat > mxfp8_8192/plot.py <<'PY'
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
p=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'results/milestones012_fixed.json')
data=json.loads(p.read_text())
if 'INVALID' in data: raise ValueError(data['INVALID'])
ss=data['summary']
stages=[x for x in ss if x.startswith('M')]
labels={'Torch':'Torch / hipBLASLt*','CK':'CK v3 example','M0':'M0: 128 tile','M1':'M1: 256 tile','M2':'M2: HTI','M3':'M3: planar scale','M4':'M4: grouped tiles'}
for i,stage in enumerate(stages):
    names=['Torch','CK']+stages[:i+1]
    vals=[ss[n]['tflops'] for n in names]
    fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
    bars=ax.bar([labels.get(n,n) for n in names],vals,color=['#777777','#b99465']+['#438bc9']*i+['#2dba8c'])
    ax.bar_label(bars,labels=[f'{v:,.0f}\nTFLOPS' for v in vals],padding=4,fontsize=10)
    ax.axhline(5000,color='#b44',linestyle='--',linewidth=1.2,label='MI355X published dense MXFP8 peak ~5000 TFLOPS')
    ax.set_ylim(0,5600);ax.set_ylabel('TFLOPS (2MNK / device time)');ax.set_title(f'{stage} | MXFP8 GEMM 8192 x 8192 x 8192 -> BF16')
    ax.legend(loc='upper left',fontsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax.tick_params(axis='x',labelsize=9)
    fig.text(.02,.005,'HIP Graph median; preparation excluded. CK uses prepacked scales. *Torch narrowly fails the preset max-error gate.',fontsize=8)
    for ext in ['png','svg']:fig.savefig(ROOT/f'plots/{stage}.{ext}',dpi=160)
    plt.close(fig)
print('Saved',stages)
PY
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/base-fixed" python bench.py --variants Torch,CK,M0,M1,M2 --output results/milestones012_fixed.json > artifacts/bench012_fixed.log 2>&1
tail -10 artifacts/bench012_fixed.log
python plot.py
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M3" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-M3" python bench.py --variants M3 --output results/M3_initial.json > artifacts/bench_M3.log 2>&1
tail -8 artifacts/bench_M3.log
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
ready Torch {'nrmse': 0.003304682672023773, 'max_abs': 15.621826171875, 'max_over_rms': 0.040462467819452286, 'finite': True, 'pass': False}
ready CK {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
ready M0 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
ready M1 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
Torch {'us': 798.7428307533264, 'tflops': 1376.5527344251798, 'p10_us': 795.2937483787537, 'p90_us': 799.9694347381592}
CK {'us': 572.5039839744568, 'tflops': 1920.530963195981, 'p10_us': 569.3156123161316, 'p90_us': 575.2247452735901}
M0 {'us': 676.1451959609985, 'tflops': 1626.1472156335815, 'p10_us': 673.4866499900818, 'p90_us': 678.033709526062}
M1 {'us': 555.158793926239, 'tflops': 1980.5353707899405, 'p10_us': 554.0575385093689, 'p90_us': 557.8171968460083}
M2 {'us': 386.63753867149353, 'tflops': 2843.778779354893, 'p10_us': 386.0682487487793, 'p90_us': 387.6402735710144}
Saved ['M0', 'M1', 'M2']
[flydsl.compile] dump 16_convert_arith_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M3/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/16_convert_arith_to_llvm.mlir
[flydsl.compile] dump 17_convert_func_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M3/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/17_convert_func_to_llvm.mlir
[flydsl.compile] dump 18_reconcile_unrealized_casts -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M3/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/18_reconcile_unrealized_casts.mlir
[flydsl.compile] dump 19_gpu_module_to_binary -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M3/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/19_gpu_module_to_binary.mlir
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M3/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-M3/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/21_final_isa.s
ready M3 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
M3 {'us': 403.3307433128357, 'tflops': 2726.0793926715005, 'p10_us': 403.1307578086853, 'p90_us': 403.42875719070435}
stderr:
[empty]<\observation|>

<|thought|>阶段柱状图已生成（plots/M0、M1、M2），修正后的 CK 实测约 1921 TFLOPS。分平面 scale 方案虽然正确，但降至约 2726 TFLOPS，暂不采纳：它破坏了原有全局读的合并性。改试只改变 LDS 读法——同一行四个 E8M0 byte 合成一次 dword 读取，再按 lane 提取 byte，保持原全局布局与同步。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
grep -R -n 'recast.*Int32\|recast_ptr\|\.to(fx.Int32).*ptr\|recast_tensor' mxfp8_8192/kernels /opt/venv/lib/python3.12/site-packages/flydsl/expr | head -50
grep -n 'ds_read' mxfp8_8192/artifacts/ir-M2/*/*.s | head -25
sed -n '1,180p' /home/yuxu/rocm-systems-decoder/projects/rocprof-trace-decoder/python/rocprof_trace_decoder/att.py
python - <<'PY'
import requests, re, html, pathlib
urls={
 'cdna4_mxfp':'https://rocm.docs.amd.com/en/latest/conceptual/precision-support.html',
 'ck_online':'https://raw.githubusercontent.com/ROCm/composable_kernel/develop/example/67_gemm_microscaling/gemm_mx_fp8.cpp',
 'cdna4_blog':'https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html',
}
for name,url in urls.items():
    try:
        r=requests.get(url,timeout=25);t=html.unescape(re.sub('<[^>]+>',' ',r.text));t=re.sub(r'\s+',' ',t) if name!='ck_online' else r.text
        pathlib.Path(f'mxfp8_8192/sources/{name}.txt').write_text(f'URL: {url}\nHTTP: {r.status_code}\nRetrieved: 2026-09-13\n{t}')
        print(name,r.status_code,len(t))
        for term in ['Swizzle','XOR','bank','MXFP8']:
            pos=t.find(term)
            if pos>=0:print(t[max(0,pos-100):pos+300])
    except Exception as e:print(e)
PY
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/M3" rocprofv3 --pmc SQ_LDS_BANK_CONFLICT SQ_INSTS_MFMA SQ_WAIT_INST_LDS SQ_WAIT_ANY SQ_INSTS_VALU SQ_INSTS_SALU --kernel-include-regex hgemm_mxfp8 --kernel-iteration-range 5-7 --output-format csv --output-directory profiles/pmc-planar -- python bench.py --variants M3 --probe --no-check > artifacts/pmc_planar.log 2>&1
tail -3 artifacts/pmc_planar.log
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
479:	ds_read_b128 v[204:207], v149
480:	ds_read_b128 v[212:215], v149 offset:4096
481:	ds_read_b128 v[208:211], v155
482:	ds_read_b128 v[216:219], v156
483:	ds_read_b128 v[220:223], v149 offset:8192
484:	ds_read_b128 v[228:231], v149 offset:12288
485:	ds_read_b128 v[224:227], v157
486:	ds_read_b128 v[232:235], v158
493:	ds_read_i8 v196, v193
494:	ds_read_i8 v197, v194
495:	ds_read_i8 v198, v195
496:	ds_read_i8 v199, v192 offset:512
497:	ds_read_i8 v200, v192 offset:1024
498:	ds_read_i8 v201, v192 offset:1536
499:	ds_read_b128 v[184:187], v160
500:	ds_read_b128 v[188:191], v161
501:	ds_read_b128 v[176:179], v162
502:	ds_read_b128 v[180:183], v163
526:	ds_read_b128 v[240:243], v165
527:	ds_read_b128 v[244:247], v166
528:	ds_read_b128 v[248:251], v167
529:	ds_read_b128 v[236:239], v164
530:	ds_read_i8 v193, v193 offset:2048
531:	ds_read_i8 v194, v194 offset:2048
553:	ds_read_b128 v[206:209], v149 offset:16384
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .bindings import Decoder
from .code_index import CodeIndex
from .codegen import CodeObject, generate_code_artifacts
from .records import ShaderDataFlags
from .rcv import (
    DEFAULT_RUN_BASE_NAME,
    RcvOutputWriter,
    normalize_output_formats,
    run_output_dir,
    write_code_json,
    write_source_snapshots,
    write_stats_csv,
)


@dataclass(frozen=True)
class AttTrace:
    """A trace file plus metadata needed for viewer output.

    The API intentionally does not derive this metadata from file names. Scripts
    that know a producer's naming convention should parse names before calling
    into this module.
    """

    path: str | Path
    shader_engine: int
    run: int = 1


def generate_att_outputs(
    traces: Iterable[AttTrace],
    *,
    code_index: CodeIndex | None = None,
    code_objects: Iterable[CodeObject] | None = None,
    source_paths: Iterable[str | Path] | None = None,
    output_dir: str | Path | None = None,
    lib_path: str | Path | None = None,
    formats: str | Iterable[str] = "json,csv",
    base_name: str = DEFAULT_RUN_BASE_NAME,
    on_warning: Callable[[Path, str], None] | None = None,
    decode_markers: bool = True,
) -> list[Path]:
    output_formats = normalize_output_formats(formats)
    trace_list = [
        AttTrace(
            path=Path(trace.path).expanduser().resolve(),
            shader_engine=int(trace.shader_engine),
            run=int(trace.run),
        )
        for trace in traces
    ]
    if not trace_list:
        raise ValueError("No ATT traces were provided.")

    if code_index is not None and code_objects is not None:
        raise ValueError("Provide only one of code_index or code_objects.")

    base_dir = Path(output_dir).expanduser().resolve() if output_dir else trace_list[0].path.parent
    snapshot_sources = (
        None
        if source_paths is None
        else tuple(Path(path).expanduser().resolve() for path in source_paths)
    )
    if code_objects is not None:
        artifacts = generate_code_artifacts(code_objects)
        code_index = artifacts.code_index
        if snapshot_sources is None:
            snapshot_sources = artifacts.source_paths

    runs = _group_traces(trace_list)

    output_dirs: list[Path] = []
    for run, run_traces in runs.items():
        run_dir = run_output_dir(
            base_dir,
            base_name,
            run,
            use_root=bool(output_dir and len(runs) == 1),
        )
        run_dir.mkdir(parents=True, exist_ok=True)

        run_code_index = (
            CodeIndex.from_document(code_index.document, load_counts=False)
            if code_index is not None
            else CodeIndex([])
        )
        writer = RcvOutputWriter(run_dir, run_code_index, formats=output_formats)

        decode_json = (
            decode_markers
            and "json" in output_formats
            and bool(run_code_index.document.get("sqtt_funcmap_layout"))
        )
        decoded = [] if decode_json else None
        with Decoder(lib_path) as decoder:
            for trace in run_traces:
                records = decoder.parse_file(
                    trace.path,
                    isa=run_code_index if code_index else None,
                )
                if on_warning is not None:
                    for info in records.info:
                        on_warning(trace.path, decoder.info_string(info))
                if decoded is None:
                    writer.add_shader_records(trace.shader_engine, records)
                else:
                    decoded.append((trace.shader_engine, records))

        if decoded is not None:
            _correct_marker_timestamps(decoded, run_code_index.document)
            for shader_engine, records in decoded:
                writer.add_shader_records(shader_engine, records)

        writer.finish()
        write_code_json(run_dir, run_code_index)
        if "csv" in output_formats:
            write_stats_csv(run_dir.parent, run_code_index, run_dir.name)
        if snapshot_sources:
            write_source_snapshots(snapshot_sources, run_dir)
        output_dirs.append(run_dir)

    return output_dirs


def _correct_marker_timestamps(decoded: list[tuple[int, object]], document: dict) -> None:
    """Correct packed marker headers in-place, leaving legacy streams alone."""
    layouts: dict[int, tuple[int, int]] = {}
    for row in document.get("sqtt_funcmap_layout", []):
        try:
            codeobj, bits, shift = map(int, row[:3])
        except (TypeError, ValueError):
            continue
        if codeobj >= 0 and 0 < bits <= 29 and 0 <= shift and bits + shift <= 32:
            layouts[codeobj] = (bits, shift)
    if not layouts:
        return

    marker_ids: dict[int, set[int]] = defaultdict(set)
    for row in document.get("sqtt_funcmap", []):
        try:
            codeobj, marker_id, kind = int(row[0]), int(row[1]), str(row[2])
        except (IndexError, TypeError, ValueError):
            continue
        if kind.lower() not in {"k", "kernel"} and marker_id >= 0:
            marker_ids[codeobj].add(marker_id)

    payloads: dict[tuple[int, int], int] = {}
    for row in document.get("sqtt_funcmap_payloads", []):
        try:
            codeobj, marker_id, count = map(int, row[:3])
        except (TypeError, ValueError):
            continue
        if marker_id in marker_ids.get(codeobj, ()) and count > 0:
            payloads[codeobj, marker_id] = count
    payload_codeobjs = {codeobj for codeobj, _marker_id in payloads}

    shaderdata: dict[tuple[int, int, int, int], list[object]] = defaultdict(list)
    occupancy: dict[tuple[int, int, int, int], list[object]] = defaultdict(list)
    for se, records in decoded:
        for record in records.shaderdata:
            shaderdata[se, record.cu, record.simd, record.wave_id].append(record)
        for record in records.occupancy:
            occupancy[se, record.cu, record.simd, record.wave_id].append(record)

    headers: dict[tuple[int, int, int, int, int], list[tuple[object, int, int]]] = defaultdict(list)
    for location, stream in shaderdata.items():
        stream.sort(key=lambda record: record.time)
        intervals = _active_codeobj_intervals(occupancy.get(location, ()))
        interval = 0
        payload_remaining = 0
        for record in stream:
            if payload_remaining:
cdna4_mxfp 404 2962
ck_online 200 4072
cdna4_blog 200 13456
ition Matrix Data Layout in DRAM Bank Conflict Check Rule ds_write_b128 ds_read_b128 Naïve Solution XOR Solution XOR Transformation Re-Index Data/Lanes Summary Additional Resources Disclaimers Avoiding LDS Bank Conflicts on AMD GPUs Using CK-Tile Framework # .author_string { font-size: 14px; font-weight: 300; line-height: 22.5px; text-transform: none; margin-bottom: 8px; font-family: var(--pst-fon
thjax_process|math|output_area"}} DOCUMENTATION_OPTIONS.pagename = 'software-tools-optimization/lds-bank-conflict/README'; Skip to main content Back to top Ctrl + K ROCm™ Blogs Home AI HPC Data Science Systems Developers Robotics ROCm blogs document.write(` `); document.write(` `); Avoiding LDS Bank Conflicts on AMD GPUs Using CK-Tile Framework Contents What’s LDS and Bank Conflict Problem Definit
E20260913 07:22:28.127533 127960268395008 output_stream.cpp:111] Opened result file: profiles/pmc-planar/mi355-gpu-45/824665_agent_info.csv
W20260913 07:22:28.130700 127960268395008 simple_timer.cpp:55] [rocprofv3] output generation ::     0.060852 sec
W20260913 07:22:28.131239 127960268395008 simple_timer.cpp:55] [rocprofv3] tool finalization ::     0.061397 sec
stderr:
[empty]<\observation|>

<|thought|>网上 AMD CK-Tile 的 LDS 优化文章也强调必须同时核对 bank 分组和全局访存，不能只追求更低冲突计数。分平面实验会作为失败消融保留；现在检查 FlyDSL 指针重解释接口，实现 scale dword 广播读，并用 ASM 确认确实生成 ds_read_b32。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
grep -R -nE 'recast|reinterpret|def .*cast' /opt/venv/lib/python3.12/site-packages/flydsl/expr | head -90
grep -R -nE 'recast|reinterpret|bitcast' /home/yuxu/FlyDSL/tests/language /home/yuxu/FlyDSL/kernels/gemm | head -55
python - <<'PY'
from pathlib import Path
import pandas as pd
for n in ['M2','planar']:
    p=next(Path(f'mxfp8_8192/profiles/pmc-{n}').glob('**/*counter_collection.csv'))
    print(n,pd.read_csv(p).groupby('Counter_Name').Counter_Value.mean().to_dict())
PY
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
/opt/venv/lib/python3.12/site-packages/flydsl/expr/numeric.py:264:            from .primitive import ptr_load, recast_iter
/opt/venv/lib/python3.12/site-packages/flydsl/expr/numeric.py:266:            typed_ptr = recast_iter(cls, ptr)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/numeric.py:270:            from .primitive import ptr_store, recast_iter
/opt/venv/lib/python3.12/site-packages/flydsl/expr/numeric.py:272:            typed_ptr = recast_iter(cls, ptr)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/numeric.py:665:    def bitcast(self, dtype):
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:162:    "recast_layout",
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:188:    "recast_iter",
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:990:def recast_layout(layout, old_type_bits, new_type_bits):
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:997:            raise TypeError(f"recast_layout only supports int/type-with-width, got type {v}")
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:998:        raise TypeError(f"recast_layout only supports int/Type, got {type(v)}")
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:1002:    return fly.recast_layout(new_type_bits=new_type_bits, old_type_bits=old_type_bits, src=layout)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:1147:        sA = make_view(recast_iter(fx.Float32, smem_base), sA_layout)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:1152:    return recast_iter(dtype, raw_ptr)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:1248:def recast_iter(result_type, src):
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:1249:    """Reinterpret a pointer / iterator as another element type (like `reinterpret_cast`).
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:1252:        smem_f32 = recast_iter(fx.Float32, get_dyn_shared())
/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py:1264:    return fly.recast_iter(result_type, src)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/typing.py:1554:    def _infer_broadcast_shape(lhs_shape, rhs_shape):
/opt/venv/lib/python3.12/site-packages/flydsl/expr/typing.py:1942:    def broadcast_to(self, target_shape) -> "Vector":
/opt/venv/lib/python3.12/site-packages/flydsl/expr/typing.py:1966:    def bitcast(self, dtype: Type[Numeric]) -> "Vector":
/opt/venv/lib/python3.12/site-packages/flydsl/expr/typing.py:2118:            typed_ptr = recast_iter(cls.dtype, ptr)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:74:def recast_type(src_type, res_elem_type) -> ir.Type:
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:138:        return arith.extf(recast_type(src.type, res_elem_type), src, fastmath=current_fastmath())
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:141:        src = arith.extf(recast_type(src.type, T.f32()), src, fastmath=current_fastmath())
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:143:        recast_type(src.type, res_elem_type),
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:154:    res_type = recast_type(src.type, res_elem_type)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:164:    res_type = recast_type(src.type, res_elem_type)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:176:    dst_ir_type = recast_type(src.type, dst_type.ir_type)
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:494:    def bitcast(self, target_type):
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:544:    def index_cast(self, target_type):
/opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/arith.py:629:def index_cast(target_type, value):
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:930:    def test_bitcast(self):
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:932:            result = vec(Float32).bitcast(Uint32)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:936:        assert "vector.bitcast" in source_ir(body)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:938:    def test_bitcast_width_change(self):
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:939:        """f32 → f16 bitcast: 8 elements * 32 bits = 256 bits → 16 elements * 16 bits."""
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:942:            result = vec(Float32).bitcast(Float16)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:946:        assert "vector.bitcast" in source_ir(body)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:956:    def test_bitcast_widen_element_shrinks_lanes(self):
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:961:            result = Vector.filled(8, 1.0, Float16).bitcast(Float32)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:965:        assert "vector.bitcast" in source_ir(body)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:969:    """``Numeric.bitcast`` reinterprets the bits at equal width."""
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:973:            i = Float32(1.0).bitcast(Int32)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:975:            back = i.bitcast(Float32)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:978:        assert "arith.bitcast" in source_ir(body)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:983:                Float32(1.0).bitcast(123)
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:1736:    64, so it has to be reinterpreted host-side first."""
/home/yuxu/FlyDSL/tests/language/test_arithmetic_types.py:1766:        """Regression guard: only the i64 path needed reinterpretation."""
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py:102:        src = fx.arith.bitcast(v2f32, src)
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py:104:    # llvm.bitcast, not arith.bitcast: the latter requires operand and result to
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py:262:                halves.append(v.bitcast(fx.Int32))  # i32x4, the K=128 MFMA operand
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py:270:        return v.bitcast(fx.Int32)
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py:376:    i64x2 = i32x4.bitcast(fx.Int64)
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py:378:    return Vec.from_elements([i64x2[0], i64x2[1], z, z], fx.Int64).bitcast(fx.Int32)
/home/yuxu/FlyDSL/kernels/gemm/fp4_gemm_4wave.py:615:        pack = Vec.from_elements([fx.Int32(a0), fx.Int32(a1), fx.Int32(b0), fx.Int32(b1)], fx.Int32).bitcast(
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_4wave.py:49:        a_i32x8 = _vector.bitcast(_T.vec(8, _T.i32), as_ir_value(a))
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_4wave.py:50:        b_i32x8 = _vector.bitcast(_T.vec(8, _T.i32), as_ir_value(b))
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_4wave.py:111:        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_4wave.py:123:                halves.append(self._vec_load_16xf8(lds_src, offset).bitcast(fx.Int32))
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_4wave.py:128:        return self._vec_load_16xf8(lds_src, lds_offset).bitcast(fx.Int32)
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_8wave.py:77:        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_8wave.py:90:                halves.append(v.bitcast(fx.Int32))
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_utils.py:43:    iter_f8 = fx.recast_iter(f8_buf_ptr_ty, iter_i8)
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_utils.py:115:        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_utils.py:132:                halves.append(v.bitcast(fx.Int32))
/home/yuxu/FlyDSL/kernels/gemm/fp8_gemm_utils.py:138:        return v.bitcast(fx.Int32)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a16w16_gfx950.py:531:    # `retile` does not allocate new data; it reinterprets the MMA register
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w4_mxscale_gfx1250.py:145:        gA_base = fx.recast_iter(fx.Int8, arg_a)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w4_mxscale_gfx1250.py:146:        gB_base = fx.recast_iter(fx.Int8, arg_b)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w4_mxscale_gfx1250.py:335:                fx.ptr_store(h.bitcast(fx.Int8), base_ptr + (row_rel * tile_n + col_rel) * 2)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w4_mxscale_gfx1250.py:346:        fx.copy(atomC, _lv(fx.recast_iter(oc, base_ptr), (tile_m, tile_n), (tile_n, 1)), gtC)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w8_gfx1250.py:149:        gA_base = fx.recast_iter(fx.Int8, arg_a)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w8_gfx1250.py:150:        gB_base = fx.recast_iter(fx.Int8, arg_b)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w8_gfx1250.py:151:        gC_base = fx.recast_iter(fx.PointerType.get(out_cls.ir_type, arg_c.address_space), arg_c)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w8_gfx1250.py:420:            gSA_base = fx.recast_iter(
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w8_gfx1250.py:424:            gSB_base = fx.recast_iter(
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w8_gfx1250.py:502:                fx.ptr_store(h.bitcast(fx.Int8), base_ptr + (row_rel * tile_n + col_rel) * 2)
/home/yuxu/FlyDSL/kernels/gemm/gemm_a8w8_gfx1250.py:515:            _lv(fx.recast_iter(out_cls, base_ptr), (tile_m, tile_n), (tile_n, 1)),
/home/yuxu/FlyDSL/kernels/gemm/mxfp4_preshuffle.py:217:        sA0_i32 = fx.recast_iter(Int32, lds.a0.ptr)
/home/yuxu/FlyDSL/kernels/gemm/mxfp4_preshuffle.py:223:        sA0_i8 = fx.recast_iter(_i8s, lds.a0.ptr)
/home/yuxu/FlyDSL/kernels/gemm/preshuffle_gemm.py:320:            sA_i8_ptr = [fx.recast_iter(Int8, lds.a0.ptr)]
/home/yuxu/FlyDSL/kernels/gemm/preshuffle_gemm.py:322:                sA_i8_ptr.append(fx.recast_iter(Int8, lds.a1.ptr))
/home/yuxu/FlyDSL/kernels/gemm/rdna3_f16_gemm.py:152:            a_i16 = a_vec.bitcast(fx.Int16)
/home/yuxu/FlyDSL/kernels/gemm/rdna3_f16_gemm.py:153:            b_i16 = b_vec.bitcast(fx.Int16)
/home/yuxu/FlyDSL/kernels/gemm/rdna3_f16_gemm.py:184:        # pointer, recast to the element dtype, project into a v8 view.
/home/yuxu/FlyDSL/kernels/gemm/rdna3_f16_gemm.py:188:            typed_ptr = fx.recast_iter(elem_dtype, ptr_off)
M2 {'SQ_INSTS_MFMA': 16777216.0, 'SQ_INSTS_SALU': 12222464.0, 'SQ_INSTS_VALU': 30998528.0, 'SQ_LDS_BANK_CONFLICT': 14680064.0, 'SQ_WAIT_ANY': 95632668.33333333, 'SQ_WAIT_INST_LDS': 43913441.333333336}
planar {'SQ_INSTS_MFMA': 16777216.0, 'SQ_INSTS_SALU': 12795904.0, 'SQ_INSTS_VALU': 31571968.0, 'SQ_LDS_BANK_CONFLICT': 2097152.0, 'SQ_WAIT_ANY': 115199576.33333333, 'SQ_WAIT_INST_LDS': 40038605.0}
stderr:
grep: /opt/venv/lib/python3.12/site-packages/flydsl/expr/__pycache__/numeric.cpython-312.pyc: binary file matches
grep: /opt/venv/lib/python3.12/site-packages/flydsl/expr/__pycache__/primitive.cpython-312.pyc: binary file matches
grep: /opt/venv/lib/python3.12/site-packages/flydsl/expr/__pycache__/typing.cpython-312.pyc: binary file matches
grep: /opt/venv/lib/python3.12/site-packages/flydsl/expr/utils/__pycache__/arith.cpython-312.pyc: binary file matches<\observation|>

<|thought|>PMC 已证实分平面布局把冲突降回约 210 万，但总等待反而上升，故不把“冲突更少”当成成功。接下来 dword 方案保持合并访存，仅改 LDS scale 读取宽度；同时小范围测试 CTA 分组，所有候选仍做完整 8192³ 数值验证。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
python - <<'PY'
from pathlib import Path
s=Path('mxfp8_8192/kernels/scaled_gemm_gfx950.py').read_text()
s=s.replace('frag[ri, ki] = src[row, scale_offset + sk].to(fx.Int32)', '''if const_expr(use_scale_chunk):
                    word_ptr = fx.recast_iter(fx.Int32, fx.get_iter(src))
                    word_offset = (row * scale_k + scale_offset + sk) // 4
                    packed = fx.ptr_load(word_ptr + word_offset)
                    frag[ri, ki] = (packed >> ((sk % 4) * 8)) & 255
                else:
                    frag[ri, ki] = src[row, scale_offset + sk].to(fx.Int32)''')
Path('mxfp8_8192/kernels/scale_dword.py').write_text(s)
p=Path('mxfp8_8192/bench.py');s=p.read_text().replace("name == 'M3'","name in ('M3','planar')").replace("('scale_planar' if name=='M3' else name)","('scale_dword' if name=='M3' else ('scale_planar' if name=='planar' else name))")
p.write_text(s)
PY
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/dword" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-dword" python bench.py --variants M3 --output results/dword.json > artifacts/bench_dword.log 2>&1
tail -8 artifacts/bench_dword.log
grep -c 'ds_read_b32' artifacts/ir-dword/*/*.s
cat > sweep.py <<'PY'
import json,subprocess,os
from pathlib import Path
from bench import CONFIGS
tests=[]
for gm in [1,2,4,8,16,32]:
    tests.append((f'gm{gm}',{**CONFIGS['M2'],'group_m':gm}))
tests += [('tile256x128',{**CONFIGS['M2'],'block_n':128}),
          ('tile128x256',{**CONFIGS['M2'],'block_m':128}),
          ('mma32',{**CONFIGS['M2'],'mma_m':32,'mma_n':32,'mma_k':64}),
          ('nw2',{**CONFIGS['M2'],'n_waves':2})]
for label,cfg in tests:
    env={**os.environ,'FLYDSL_RUNTIME_CACHE_DIR':str(Path('cache/sweep').resolve())}
    cmd=['python','bench.py','--variants','M2','--config',json.dumps(cfg),'--rounds','7','--launches','32','--output',f'results/sweep_{label}.json']
    with open(f'artifacts/sweep_{label}.log','w') as f:
        r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=150)
    tail=Path(f'artifacts/sweep_{label}.log').read_text().splitlines()[-2:]
    print(label,r.returncode,*tail,flush=True)
PY
python sweep.py > artifacts/sweep.log 2>&1
cat artifacts/sweep.log
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/venv/lib/python3.12/site-packages/flydsl/expr/meta.py", line 175, in wrapper
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "/opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py", line 1263, in recast_iter
    result_type = PointerType.get(result_type, src.memspace, src.alignment)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: alignment must be a positive multiple of element byte size (4), got 1
gm1 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 435.0861608982086, 'tflops': 2527.1123896612244, 'p10_us': 431.67083859443665, 'p90_us': 437.643164396286}
gm2 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 396.38444781303406, 'tflops': 2773.8515823270036, 'p10_us': 396.1339294910431, 'p90_us': 396.5991735458374}
gm4 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 392.57684350013733, 'tflops': 2800.755179477659, 'p10_us': 391.98562502861023, 'p90_us': 393.12360286712646}
gm8 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 392.2055959701538, 'tflops': 2803.4062723053826, 'p10_us': 391.97285175323486, 'p90_us': 392.82610416412354}
gm16 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 396.49444818496704, 'tflops': 2773.0820262660304, 'p10_us': 395.77914476394653, 'p90_us': 396.9114124774933}
gm32 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 437.1999204158783, 'tflops': 2514.8943914036167, 'p10_us': 434.4151258468628, 'p90_us': 439.17316794395447}
tile256x128 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 487.14175820350647, 'tflops': 2257.0670841908654, 'p10_us': 486.606240272522, 'p90_us': 487.40473985671997}
tile128x256 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 472.98282384872437, 'tflops': 2324.6333108444132, 'p10_us': 472.39227294921875, 'p90_us': 473.6457645893097}
mma32 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 415.89343547821045, 'tflops': 2643.734028914736, 'p10_us': 415.4549300670624, 'p90_us': 416.3511633872986}
nw2 0 ready M2 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True} M2 {'us': 1570.7224607467651, 'tflops': 700.0037595777816, 'p10_us': 1562.7045154571533, 'p90_us': 1582.4276208877563}
stderr:
grep: artifacts/ir-dword/*/*.s: No such file or directory<\observation|>

<|thought|>CTA 分组、32×32 MFMA 和更窄 tile 都没有超过 M2，已保存负收益。dword 版本编译器拒绝了仅 1-byte 对齐的指针类型；实际 scale LDS 分配及所有 slot 偏移都满足 4-byte 对齐，改用显式对齐类型表达这一事实，而不是更改地址或放松正确性。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
sed -n '1230,1275p' /opt/venv/lib/python3.12/site-packages/flydsl/expr/primitive.py
sed -n '208,228p' /home/yuxu/FlyDSL/kernels/gemm/mxfp4_preshuffle.py
python - <<'PY'
from pathlib import Path
p=Path('mxfp8_8192/kernels/scale_dword.py');s=p.read_text().replace('word_ptr = fx.recast_iter(fx.Int32, fx.get_iter(src))','''raw_ptr = fx.get_iter(src)
                    word_ptr = fx.recast_iter(fx.PointerType.get(fx.Int32.ir_type, raw_ptr.memspace, 4), raw_ptr)''');p.write_text(s)
PY
cd mxfp8_8192
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/dword" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-dword" python bench.py --variants M3 --output results/dword.json > artifacts/bench_dword.log 2>&1
tail -10 artifacts/bench_dword.log
grep -c 'ds_read_b32' artifacts/ir-dword/*/*.s || true
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:

@dsl_loc_tracing
def ptr_store(value, ptr):
    """Store *value* into *ptr*. Types must match the pointer's element type.

    Examples:
        ptr_store(val, ptr)
    """
    from .numeric import Numeric

    if isinstance(value, Numeric):
        value = value.ir_value()
    elif not isinstance(value, ir.Value):
        value = ptr.element_type(value).ir_value()
    return fly.ptr_store(value, ptr)


@dsl_loc_tracing
def recast_iter(result_type, src):
    """Reinterpret a pointer / iterator as another element type (like `reinterpret_cast`).

    Examples:
        smem_f32 = recast_iter(fx.Float32, get_dyn_shared())
    """
    from .numeric import Numeric

    if isinstance(result_type, type):
        if issubclass(result_type, Numeric):
            result_type = result_type.ir_type
        else:
            raise TypeError(
                f"result_type must be a Numeric subclass or a fly Pointer, got unsupported class {result_type!r}"
            )
        result_type = PointerType.get(result_type, src.memspace, src.alignment)
    return fly.recast_iter(result_type, src)


@dsl_loc_tracing
def memref_alloca(memref_type, layout):
    return fly.memref_alloca(memref_type, layout)


@dsl_loc_tracing
def memref_load_vec(memref):
    from .typing import Vector

                    fx.make_layout(65536 * a_row_bytes, 1),
                )
            ),
            max_size=False,
            num_records_bytes=a_nrec,
        )
        a_flat_div = fx.logical_divide(a_flat, fx.make_layout(1, 1))
        lds = fx.SharedAllocator().allocate(SharedA).peek()
        # A-LDS modeled as i32 (16B = 4 i32): fx.copy is dtype-agnostic, only the MMA cares.
        sA0_i32 = fx.recast_iter(Int32, lds.a0.ptr)
        lds_db = fx.Int32(fx.ptrtoint(lds.a1.ptr)) - fx.Int32(fx.ptrtoint(lds.a0.ptr))  # ping/pong byte stride
        lds_db_i32 = lds_db // 4
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
        dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        _i8s = fx.PointerType.get(Int8.ir_type, fx.AddressSpace.Shared, 512)
        sA0_i8 = fx.recast_iter(_i8s, lds.a0.ptr)

        def _iter_of(parity):  # parity in {0,1} (runtime) -> i32 LDS iterator
            return fx.add_offset(sA0_i32, parity * lds_db_i32)

        def _lds_view(base_iter, off_i32):
[flydsl.compile] dump 14_gpu_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/14_gpu_to_llvm.mlir
[flydsl.compile] dump 15_convert_vector_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/15_convert_vector_to_llvm.mlir
[flydsl.compile] dump 16_convert_arith_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/16_convert_arith_to_llvm.mlir
[flydsl.compile] dump 17_convert_func_to_llvm -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/17_convert_func_to_llvm.mlir
[flydsl.compile] dump 18_reconcile_unrealized_casts -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/18_reconcile_unrealized_casts.mlir
[flydsl.compile] dump 19_gpu_module_to_binary -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/19_gpu_module_to_binary.mlir
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dword/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/21_final_isa.s
ready M3 {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
M3 {'us': 419.01594400405884, 'tflops': 2624.0329121350796, 'p10_us': 418.820196390152, 'p90_us': 419.2531883716583}
36
stderr:
[empty]<\observation|>

<|thought|>dword 读取确实生成了 ds_read_b32，但增加了提取指令，实测退化至约 2624 TFLOPS，因此不采纳。保持 M2 为当前最佳，继续检查 direct-to-LDS 的编译器调度栅栏；只尝试放宽单批 A/B DMA 内部调度限制，保留所有硬件 barrier 和 vmcnt 等待，验证能否减少 issue 串行化。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
grep -n 'def async_load_operand\|sched_barrier' mxfp8_8192/kernels/gemm_a16w16_gfx950.py | head -65
sed -n '280,430p' mxfp8_8192/kernels/gemm_a16w16_gfx950.py
grep -n 'class MFMA_Scale' /opt/venv/lib/python3.12/site-packages/flydsl/expr/rocdl/cdna4.py
grep -nE 'sched_barrier|async_load_bytes' mxfp8_8192/kernels/gemm_a16w16_gfx950_utils.py | head -45
sed -n '1160,1215p' mxfp8_8192/kernels/scaled_gemm_gfx950.py
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
329:def async_load_operand(
379:        rocdl.sched_barrier(0)
381:        rocdl.sched_barrier(0)
670:    rocdl.sched_barrier(0)
682:        rocdl.sched_barrier(0)
937:    def consume(frag_C, frag_A, frag_B, emit_sched_barrier):
938:        if const_expr(emit_sched_barrier):
939:            rocdl.sched_barrier(0)
949:        if const_expr(emit_sched_barrier):
950:            rocdl.sched_barrier(0)
1027:    rocdl.sched_barrier(0)
1030:    rocdl.sched_barrier(0)
1032:    rocdl.sched_barrier(0)
1036:    rocdl.sched_barrier(0)
1118:    rocdl.sched_barrier(0)
1121:    rocdl.sched_barrier(0)
1123:    rocdl.sched_barrier(0)
1126:    rocdl.sched_barrier(0)
    name += "_phti" if param.use_half_tile_interleaved else "_pft"
    return name


def make_gemm_ab_lds_layouts(rows_a, rows_b, block_k, a_is_transposed, b_is_transposed):
    return (
        make_lds_layout(rows_a, block_k, a_is_transposed),
        make_lds_layout(rows_b, block_k, not b_is_transposed),
    )


def make_gemm_ab_load_context(
    elem_dtype,
    tiled_mma,
    copy_tid,
    load_tid,
    ks_begin,
    param: GemmA16W16Gfx950Param,
):
    uni_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), elem_dtype)
    buffer_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_dtype)
    async_g2s_copy_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)

    if const_expr(param.a_is_transposed):
        a_s2r_copy_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem_dtype)
        a_tiled_copy_atom = a_s2r_copy_atom
    else:
        a_s2r_copy_atom = uni_copy_atom
        a_tiled_copy_atom = buffer_copy_atom
    if const_expr(not param.b_is_transposed):
        b_s2r_copy_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem_dtype)
        b_tiled_copy_atom = b_s2r_copy_atom
    else:
        b_s2r_copy_atom = uni_copy_atom
        b_tiled_copy_atom = buffer_copy_atom

    return GemmABLoadContext(
        wave_offset=get_wave_lds_offset(load_tid, param.async_load_bytes),
        tid=load_tid,
        ks_begin=ks_begin,
        param=param,
        async_g2s_copy_atom=async_g2s_copy_atom,
        a_s2r_copy_atom=a_s2r_copy_atom,
        b_s2r_copy_atom=b_s2r_copy_atom,
        thr_copy_a=fx.make_tiled_copy_A(a_tiled_copy_atom, tiled_mma).get_slice(copy_tid),
        thr_copy_b=fx.make_tiled_copy_B(b_tiled_copy_atom, tiled_mma).get_slice(copy_tid),
    )


def async_load_operand(
    operand: AsyncLoadOperand,
    lds_base,
    global_outer_offset,
    k_tile,
):
    context = operand.context
    param = context.param
    tid = context.tid
    block_threads = param.block_threads
    async_load_vec_size = param.async_load_bytes // param.in_data_bytes
    ldg_x_threads = param.ldg_x_threads
    block_k = param.block_k
    elem_bytes = operand.src_base.dtype.width // 8
    lds_ptr = lds_base + fx.Int32(context.wave_offset) // elem_bytes
    g2s_copy_layout = fx.make_layout(async_load_vec_size, 1)
    for i in range_constexpr(operand.load_iters):
        global_tid = block_threads * i + tid
        if const_expr(operand.is_k_major):
            outer_x_threads = operand.outer_tile_size // async_load_vec_size
            outer_lds_idx = global_tid % outer_x_threads * async_load_vec_size
            k_local_idx = global_tid // outer_x_threads
            outer_local_idx = swizzled_contiguous_idx(
                outer_lds_idx,
                k_local_idx,
                operand.lds_layout,
                operand.outer_tile_size,
            )
            global_k_idx = context.ks_begin + k_tile * block_k + k_local_idx
        else:
            outer_local_idx = global_tid // ldg_x_threads
            k_local_idx = global_tid % ldg_x_threads * async_load_vec_size
            global_k_idx = (
                context.ks_begin
                + k_tile * block_k
                + swizzled_contiguous_idx(
                    outer_local_idx,
                    k_local_idx,
                    operand.lds_layout,
                    block_k,
                )
            )
        global_outer_idx = global_outer_offset + outer_local_idx
        safe_global_outer_idx = (global_outer_idx < operand.outer_bound).select(global_outer_idx, 0)
        if const_expr(operand.is_k_major):
            global_offset = global_k_idx * operand.leading_stride + safe_global_outer_idx
        else:
            global_offset = safe_global_outer_idx * operand.leading_stride + global_k_idx
        src = fx.make_view(operand.src_base + global_offset, g2s_copy_layout)
        dst = fx.make_view(lds_ptr, g2s_copy_layout)
        rocdl.sched_barrier(0)
        fx.copy_atom_call(context.async_g2s_copy_atom, src, dst)
        rocdl.sched_barrier(0)
        if i < operand.load_iters - 1:
            lds_ptr = lds_ptr + block_threads * async_load_vec_size


@flyc.jit
def write_cshuffle_vec_to_global(
    out,
    out_buf,
    global_offset,
    c_vec,
    is_split_k,
    is_fp32_output,
):
    vec_size = c_vec.numel
    elem_dtype = c_vec.dtype
    if const_expr(is_fp32_output):
        c_vec_global = c_vec.to(fx.Float32)
        if const_expr(is_split_k):
            atomic_atom = fx.make_copy_atom(fx.rocdl.BufferAtomicAdd(fx.Float32), fx.Float32)
            scalar_layout = fx.make_layout(1, 1)
            scalar_frag = fx.make_rmem_tensor(scalar_layout, fx.Float32)
            for elem_idx in range_constexpr(vec_size):
                scalar_frag.store(
                    fx.Vector.from_elements(
                        [c_vec_global[elem_idx]],
                        fx.Float32,
                    )
                )
                scalar_dst = fx.make_view(
                    fx.get_iter(out_buf) + global_offset + elem_idx,
                    scalar_layout,
                )
                fx.copy_atom_call(atomic_atom, scalar_frag, scalar_dst)
        else:
            fx.ptr_store(c_vec_global, fx.get_iter(out) + global_offset)
    elif const_expr(is_split_k):
        atomic_atom = fx.make_copy_atom(fx.rocdl.BufferAtomicPkAdd(elem_dtype), elem_dtype)
        pair_layout = fx.make_layout(2, 1)
        pair_frag = fx.make_rmem_tensor(pair_layout, elem_dtype)
        for pair_idx in range_constexpr(vec_size // 2):
            pair = fx.Vector.from_elements(
                [
                    c_vec[pair_idx * 2],
                    c_vec[pair_idx * 2 + 1],
                ],
                elem_dtype,
            )
            pair_frag.store(pair)
            pair_dst = fx.make_view(
248:        rocdl.sched_barrier(0)
371:def get_wave_lds_offset(tid, async_load_bytes):
374:        fx.Int64(tid // GFX950_WAVE_SIZE * GFX950_WAVE_SIZE * async_load_bytes),
                frag_B_retile[None, None, block_k_iter],
            )
        if const_expr(use_lds_scale):
            return frag_B, load_scale_fragment(
                smem_sb, half_block_n, wid % n_waves, n_waves, scale_b_stage_bytes, n_part, read_stage, k_tile,
            )
        return frag_B

    def consume(frag_C, frag_A, frag_B, m_part, n_part, k_tile, emit_sched_barrier):
        if const_expr(use_lds_scale):
            frag_A, frag_SA = frag_A
            frag_B, frag_SB = frag_B
        if const_expr(emit_sched_barrier):
            rocdl.sched_barrier(0)
        for block_k_iter in range_constexpr(block_k // param.mma_k):
            if const_expr(use_lds_scale):
                mxfp8_gemm(
                    frag_C, frag_A[None, None, block_k_iter], frag_B[None, None, block_k_iter],
                    frag_SA[None, block_k_iter], frag_SB[None, block_k_iter],
                    tid, 0, 0, 0, half_block_m, half_block_n, param, scales_are_fragments=True,
                )
            elif const_expr(param.in_dtype_id == SCALED_GEMM_DTYPE_MXFP8):
                mxfp8_gemm(
                    frag_C,
                    frag_A[None, None, block_k_iter],
                    frag_B[None, None, block_k_iter],
                    scale_a_buf,
                    scale_b_buf,
                    tid,
                    block_m_offset + m_part * half_block_m,
                    block_n_offset + n_part * half_block_n,
                    ks_begin + k_tile * block_k + block_k_iter * param.mma_k,
                    m,
                    n,
                    param,
                )
            else:
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A[None, None, block_k_iter],
                    frag_B[None, None, block_k_iter],
                    frag_C,
                    traversal_order=fx.GemmTraversalOrder.KNM,
                )
        if const_expr(emit_sched_barrier):
            rocdl.sched_barrier(0)

    def half_c_base(m_part, n_part):
        tile_idx = m_part * 2 + n_part
        return smem_c + tile_idx * half_block_m * half_block_n

    def store_half_tile_to_lds(m_part, n_part, frag_C):
        sC = fx.make_view(half_c_base(m_part, n_part), c_lds_layout)
        for i in range_constexpr(fx.size(frag_C.shape).unpack()):
            row = fx.get_scalar(thr_mma_cRow[i])
stderr:
[empty]<\observation|>

<|thought|>当前最佳已有 2840 TFLOPS 量级，但距离约 5000 TFLOPS 峰值仍有明显差距。下一组只测试两个可解释的源码变动：DMA 批内放宽调度栅栏、MFMA 的 M/N 遍历顺序；这两项分别运行，不把组合收益混为单一原因。<\thought|>
<|action|>run_cmd<\action|>
<|action_input|>
```text
python - <<'PY'
from pathlib import Path
base=Path('mxfp8_8192/kernels/scaled_gemm_gfx950.py').read_text()
helper=Path('mxfp8_8192/kernels/gemm_a16w16_gfx950.py').read_text()
start=helper.index('def async_load_operand(');end=helper.index('\n\n@flyc.jit',start)
part=helper[start:end]
part=part.replace('    for i in range_constexpr(operand.load_iters):','    rocdl.sched_barrier(0)\n    for i in range_constexpr(operand.load_iters):')
part=part.replace('        rocdl.sched_barrier(0)\n','')
part+='\n    rocdl.sched_barrier(0)\n'
helper=helper[:start]+part+helper[end:]
Path('mxfp8_8192/kernels/dma_helper.py').write_text(helper)
Path('mxfp8_8192/kernels/dma_batch.py').write_text(base.replace('from .gemm_a16w16_gfx950 import (','from .dma_helper import ('))
old='''    for ni in range_constexpr(fx.size(frag_B.shape[1]).unpack()):
        for mi in range_constexpr(fx.size(frag_A.shape[1]).unpack()):
            fx.gemm('''
new='''    for mi in range_constexpr(fx.size(frag_A.shape[1]).unpack()):
        for ni in range_constexpr(fx.size(frag_B.shape[1]).unpack()):
            fx.gemm('''
assert old in base
Path('mxfp8_8192/kernels/traversal.py').write_text(base.replace(old,new))
p=Path('mxfp8_8192/bench.py');s=p.read_text().replace("name in ('M3','planar')","name in ('M3','planar','dma_batch','traversal')");p.write_text(s)
PY
cd mxfp8_8192
for v in dma_batch traversal; do
FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/$v" FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$PWD/artifacts/ir-$v" python bench.py --variants "$v" --output "results/$v.json" > "artifacts/bench_$v.log" 2>&1
tail -4 "artifacts/bench_$v.log"
done
```
<\action_input|>

<|observation|>command succeeded
returncode: 0
stdout:
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dma_batch/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-dma_batch/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/21_final_isa.s
ready dma_batch {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
dma_batch {'us': 392.03938841819763, 'tflops': 2804.5947939371977, 'p10_us': 391.8968975543976, 'p90_us': 392.3474967479706}
[flydsl.compile] dump 20_llvm_ir -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-traversal/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/20_llvm_ir.ll
[flydsl.compile] dump 21_final_isa -> /home/yuxu/experiments/agent/mxfp8_8192/artifacts/ir-traversal/hgemm_mxfp8_t256x256x128x2_ks1_w2x4x1_gm0_bias0_lnt_phti_0/21_final_isa.s
ready traversal {'nrmse': 0.001656077685765922, 'max_abs': 7.85205078125, 'max_over_rms': 0.02033778466284275, 'finite': True, 'pass': True}
traversal {'us': 393.51001381874084, 'tflops': 2794.1134638633584, 'p10_us': 393.3196783065796, 'p90_us': 393.8081204891205}
stderr:
[empty]<\observation|>



<|observation|>Reached max_steps=20. Stop and provide the best final answer from the collected observations.<\observation|>

<|thought|>已完成三个有效优化阶段、8192³ 实测、正确性检查及柱状图，并采集了解码后的 Thread Trace、PMC 和 ASM。最佳为 M2；后续源码消融均未稳定超过它，应保留负结果，不宣称已提交排行榜或达到峰值。<\thought|>
<|final_answer|>
已在这台 **gfx950、256 CU、288 GB GPU** 上实际运行。当前最佳 **2843.8 TFLOPS，386.64 μs**。

代码、原始数据、柱状图、ASM 和 Thread Trace 均在 [`mxfp8_8192/`](mxfp8_8192/) 下。**这是可复现的本机打榜候选，还没有提交外部排行榜，也不是性能极限。**

## 1. 算子与计时口径

- **Shape：8192 × 8192 × 8192**
- 输入：E4M3 FP8；沿 K 每 32 个元素一个 E8M0 scale。
- 计算：`dequant(A) @ dequant(B).T`，FP32 累加、BF16 输出。
- 没有把 MXFP8 换成普通 FP8，也没有特化输入内容。
- HIP Graph：每样本 64 次 GEMM、15 轮，交替顺序，报告中位数。
- 计时排除编译、量化、参考计算和准备操作；复用输入、预分配输出；正式成绩不带 profiler。
- CK 使用官方 **microscaling v3 示例实例**，输出改为 BF16；需要在计时外重排 scale。**它不代表穷尽调优后的最强 CK。**

AMD [MI355X 官方规格](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)本次联网查到：**稠密 MXFP8 约 5000 TFLOPS**，不能拿 MXFP4 或稀疏的 10.1 PFLOPS 当分母。当前结果约为该公布峰值的 **56.9%**。

## 2. Milestone 实测与图表

以下取同一轮修正后的公平对比，原始数据见 [milestones012_fixed.json](mxfp8_8192/results/milestones012_fixed.json)。

| 版本 | 时间 μs ↓ | TFLOPS ↑ | 相对上一阶段吞吐提升 |
|---|---:|---:|---:|
| Torch `_scaled_mm`¹ | 798.74 | 1376.6 | — |
| CK microscaling v3 示例 | 572.50 | 1920.5 | — |
| **M0：128×128 tile** | 676.15 | 1626.1 | 基线 |
| **M1：256×256 tile** | 555.16 | 1980.5 | **+21.8%** |
| **M2：HTI 错峰流水** | **386.64** | **2843.8** | **+43.6%** |

M2 相对 M0 **1.75×**，相对该 CK 实例 **1.48×**，相对本次 Torch 路径 **2.07×**。

### M0：建立正确的原生 MXFP8 基线

采用现有本地 FlyDSL 实现的独立源码快照，配置为：

- `128×128×128` tile，4 waves，双缓冲；
- 原生 `MFMA_Scale`；
- A/B 与 scale 经 direct-to-LDS 搬运；
- 独立 FP32 反量化参考验证完整输出。

这部分是**复用并验证现有实现**，不是声称从零编写。

![M0 与 Torch、CK 对比](mxfp8_8192/plots/M0.png)

### M1：增大 tile，提高数据复用

调整为 `256×256×128`、8 waves，减少重复 A/B 加载及 CTA 数量。

收益成立，但 ASM 和 profiler 暴露了代价：**出现寄存器 spill，scratch size 为 100 bytes**。因此下一步不是继续扩大 tile，而是压低片段同时存活的压力。

![M1 与 Torch、CK 对比](mxfp8_8192/plots/M1.png)

### M2：Half-Tile Interleaved 流水

保持大 tile，启用 HTI：

- 将半 tile 的搬运与计算错峰；
- 重用 A/B fragment 及对应 scale；
- scale 按四个 K-tile 成块预取、双缓冲；
- 保留硬件同步及 `vmcnt` 完成协议。

实测 **2843.8 TFLOPS**，且消除了 M1 的 spill。

![M2 与 Torch、CK 对比](mxfp8_8192/plots/M2.png)

图表同时提供 SVG：[`plots/`](mxfp8_8192/plots/)。

## 3. Thread Trace + ASM 的实际发现

不是仅凭跑分猜原因：

| 指标 | M0 | M1 | M2 |
|---|---:|---:|---:|
| ASM LDS 分配 | 68 KiB | 136 KiB | 144 KiB |
| ASM VGPR spill count | 0 | 36 | 0 |
| PMC 动态 MFMA 数 | 16,777,216 | 16,777,216 | 16,777,216 |
| LDS bank-conflict counter | 2,097,152 | 2,097,152 | 14,680,064 |

- **M0 Thread Trace**：热点包含 `buffer_load_* ... lds`、`s_waitcnt vmcnt(0)` 和 `s_barrier`，支持优先改善数据复用及搬运/计算重叠。
- **M1 → M2**：MFMA 工作量不变，spill 消失，VALU/SALU 指令与总等待计数下降，支持 HTI 的收益。
- **M2 并非所有指标都更好**：scale LDS 冲突明显增加，是后续实验的切入点。

Trace 已实际采集并解码，包含原始 `.att`、code object、逐指令统计和 viewer JSON：

- [`profiles/att-M0/`](mxfp8_8192/profiles/att-M0/)
- [`profiles/att-M2/`](mxfp8_8192/profiles/att-M2/)
- [`artifacts/ir-M2/`](mxfp8_8192/artifacts/ir-M2/)

**注意：**Thread Trace 只采选定 CU/SE；跨 wave 的 Stall 数不能直接相加当 kernel 墙钟时间。

## 4. 后续消融：没有收益的也保留

结合 AMD 的 [LDS bank-conflict 优化文章](https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html)，继续测试了：

| 候选 | 单独运行 TFLOPS | 结论 |
|---|---:|---|
| scale chunk：4 → 2 | 2529.8 | 退化 |
| scale chunk：4 → 8 | 2816.0 | 未超过 M2 |
| scale LDS 分平面布局 | 2726.1 | 冲突减少，但整体退化 |
| scale 改 dword 读取、按 lane 提取 | 2624.0 | ASM 确认 `ds_read_b32`，仍退化 |
| 放宽 DMA 批内编译器调度栅栏 | 2804.6 | 未证明收益 |
| 调换 MFMA M/N 遍历顺序 | 2794.1 | 未证明收益 |

其中分平面布局把 bank-conflict 从 **1468 万降到 210 万**，但总等待增加、性能下降。这直接说明：**不能只优化一个 counter 而忽略全局访存与指令开销。**

CTA 分组、较窄 tile、32×32 MFMA 的小范围扫描同样未超过 M2。**这些候选未设为默认最佳版本。**

## 5. 正确性与限制

- M0/M1/M2 和 CK 均通过完整 8192³、非均匀 scale 的独立 FP32 参考检查。
- FlyDSL 的 NRMSE 约 **0.001656**。
- ¹ Torch 的 NRMSE 约 **0.003305**，但 `max_abs / reference_RMS = 0.040462`，略超过预设 `0.04` 门限。**没有放宽门限，图中已标注。**这不等于认定 Torch 实现有 bug。
- 曾发现 CK 捕获到了错误 stream，产生空 Graph。该轮数据已明确标记 **INVALID**；上述表格和图表使用修复后的重测结果。
- 尚未完成多随机种子、特殊值、长时间压力及完整边界回归；本次结果主要针对用户指定的 **8192³**。

## 6. 使用与复测

最佳内核入口：

```python
from kernels.scaled_gemm_gfx950 import scaled_gemm

# A: [8192,8192], B: [8192,8192]，均为行优先 FP8
# SA/SB: [8192,256]，uint8 E8M0 编码
C = scaled_gemm(
    A, B.T, SA, SB,
    user_kwargs=dict(
        block_m=256, block_n=256, block_k=128,
        stages=2, m_waves=2, n_waves=4,
        use_half_tile_interleaved=True,
    ),
)
```

复现对比和柱状图：

```bash
cd mxfp8_8192
./build_ck.sh

FLYDSL_RUNTIME_CACHE_DIR="$PWD/cache/recheck" \
python bench.py --variants Torch,CK,M0,M1,M2 \
  --rounds 15 --launches 64 --output results/recheck.json

python plot.py results/recheck.json
```

**当前交付结论：选择 M2，2843.8 TFLOPS；保留所有负收益消融，不把尚未实现的峰值或排行榜名次当成果。**
<\final_answer|>

```