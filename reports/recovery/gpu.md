# GTX 1660 SUPER recovery and isolated GPU measurements

Measured locally on Windows, 2026-12-26. NVIDIA driver 560.94, 6144 MiB. These are research and compatibility results. No model was approved or changed.

## Worker and CUDA

The inherited GPU tag 41046ae17b80 already contained a complete cu126 training environment. Its first Docker run spent several minutes unpacking the image after earlier build history showed an error. No repeated build was needed for these probes. The CPU API and worker were left running. All probes used Docker network none, with the benchmark client sharing only its isolated server's loopback. Model mounts were read-only.

- PyTorch 2.14.1+cu126 ran a checked 256 × 256 tensor product. Deleting the input freed 262,144 allocated bytes. The CUDA context retained memory. A process-local 1% allocator limit induced a controlled OutOfMemoryError. CPU computation then passed, and CUDA computation passed after restoring the allocator limit. This does not test a movie job retry or driver reset.
- CTranslate2 4.9.5 returned identical Khmer outputs on GPU and CPU for two short Mandarin greetings. GPU INT8/FP16 model load, inference and unload took 9.256, 0.356 and 0.417 seconds. CPU INT8 took 5.110, 0.841 and 0.358 seconds. The CPU ran second. Filesystem cache state differs. The Transformers tokenizer emitted a regex warning and the greeting translation requires review.
- The stock ONNX Runtime only exposed Azure and CPU providers. A separate checksum-verified [PyPI ONNX Runtime GPU 1.23.2](https://pypi.org/project/onnxruntime-gpu/1.23.2/) wheel, installed into an ephemeral directory, ran the installed pyannote segmentation graph on a 10-second silence tensor. Its profile recorded 42 CUDA kernel events and a finite 1 × 589 × 7 output. Some nodes ran on CPU. This demonstrates compatibility with the [CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). The normal Sherpa pipeline remains CPU.
- Three real CUDA LoRA steps on M2M100 revision 55c2e61bbf05 with the project greeting smoke data gave losses 3.4837, 3.5169 and 3.2556, 0.47 s/step and peak reserved VRAM of 2,016 MiB. This smoke run did not save weights or evaluate language quality. bitsandbytes 0.51.0 imported successfully.

Raw outputs are in [gpu-verify.log](gpu-verify.log) and [gpu-lora.log](gpu-lora.log).

## Hy-MT2

The worker's llama-cpp-python 0.3.38 reports no GPU offloading capability. Passing a layer count alone cannot enable it. The existing separate local CUDA llama-server image 2a259d5e4682, build b1-7013832, ran the original SHA256-verified Q4_K_M revision 6c541cd9ceb0 with 99 requested GPU layers and 1,024 context tokens. The first load took 12.84 s. GPU sampling showed 67–73% utilization and about 2,080 MiB total VRAM during generation, returning to 815 MiB after shutdown. Server peak RSS was 1,847,360 KiB. Container CPU usage accumulated to 166.09 s including startup, warm-up and scoring. No ports were published. This is a benchmark backend and does not change desktop GGUF routing.

The paired run used the first 100 NTREX v2 test lines with references and then the first five movie source lines without references. The existing prompt, stop strings, sanitization, empty context, temperature 0.2 and repeat penalty 1.05 were shared. Seed 193. Generated tokens include stop tokens as counted by the server. Time includes loopback overhead and excludes model loading and scoring. Raw generations and finish reasons are in [the benchmark directory](mt-hymt2-1.8b-gguf/).

The default dynamic budget yielded chrF 29.47 and character BLEU 28.94 on 100 lines in 157.126 s, 0.636 lines/s and 87.44 generated tokens/s (13,738 tokens). 73 of 100 references and all five movie outputs exhausted the token budget. The additional movie lines took 3.909 seconds. The prior five-line CPU result is unsuitable for a speedup comparison.

## Reproduction

Run from the repository root using the existing local images. The optional GPU wheel must be the PyPI cp312 Linux x86_64 wheel for 1.23.2. The wrapper checks SHA256 and installs it without network access inside an ephemeral container. Omit the parameter to inspect stock providers.

~~~powershell
.\scripts\gpu\verify_worker.ps1 -OnnxWheel (Get-Item "$env:TEMP\onnxruntime_gpu-1.23.2*whl").FullName
docker run --rm --network none --gpus all -e HF_HUB_OFFLINE=1 -v "${PWD}/data/models:/data/models:ro" shadow-ai-studio:gpu python -m shadow.training.smoke /data/models/mt-m2m100-418m-base/55c2e61bbf05 --steps 3 --method lora
.\scripts\gpu\paired_hymt.ps1
.\scripts\gpu\paired_hymt.ps1 -Extended
~~~

The paired benchmark resumes completed batches for the pinned model and inputs. Keep saved results in a separate directory before intentionally repeating a run with changed inference settings.

## Extended budget experiment

A second run with the same model, prompt and inputs raised the completion ceiling to 384 tokens. The server took 18.78 s to load. Its peak RSS was 2,192,712 KiB. Container CPU time including startup was 199.08 s. The benchmark reached 72 °C, 78% GPU utilization and 2,142 MiB total device usage at one sample. After the isolated server exited at 16:22:36, total device usage was 809 MiB. Timings are end-to-end single runs with concurrent CPU work and different filesystem caches.

| NTREX first 100 | chrF | Character BLEU | Seconds | Lines/s | Generated tokens | Tokens/s | Length stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original dynamic cap | 29.47 | 28.94 | 157.126 | 0.636 | 13,738 | 87.44 | 73 |
| 384-token ceiling | 36.80 | 41.12 | 189.307 | 0.528 | 18,870 | 99.68 | 8 |

The five additional movie lines completed in 5.285 s with zero length stops. Automatic results support the larger budget at a throughput cost. Eight reference outputs still exhausted it, and naturalness and meaning require human review. The application adapter now applies this ceiling only to Hy-MT2, honors explicit shorter limits and reserves context space for the prompt and chat template. Length stops are surfaced in last_flags on both fresh and cached results. This change needs a worker built from the updated source to affect desktop inference.

Three targeted Docker tests passed (tests/test_hymt_budget.py and the existing llama cache regression in tests/test_core.py). The CPU llama-cpp-python adapter also decoded the first real movie line with the mounted GGUF and updated source under network none. An explicit three-token budget emitted a token_limit flag as expected. See [the actual outputs](gpu-adapter-cpu.log). This latter test injected a directly loaded model, bypassing the Docker registry after an isolated host database copy lacked its entry.

Later selective retry cleared the eight remaining length stops. See ../../BENCHMARK_RESULTS.md for the final paired metrics.
