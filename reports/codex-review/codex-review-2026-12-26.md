# Shadow AI Studio — Engineering review

**Overall assessment:** The architecture is reasonable for a local AI workstation, particularly sequential inference, model unloading, checkpointing and INT8 translation. However, offline enforcement, checkpoint correctness, worker concurrency and GPU memory management need attention before relying on unattended, feature-length processing.

Reviewed the current working tree, including uncommitted changes and new files. No files were modified.

## 1. Concrete defects and race conditions

| Severity | Finding | Evidence |
|---|---|---|
| **High** | **Offline mode permits network access.** Dataset sampling bypasses the registry's offline guard and calls `urlopen()` directly. The desktop can display “Offline” while downloads remain possible. | `shadow/datasets/catalog.py:25–29`, `shadow/datasets/samples.py:22–25`, `shadow/registry.py:118–119`, `desktop/pages.py:251–259` |
| **High** | **Worker recovery can duplicate running jobs.** Every worker startup requeues active jobs without checking ownership or heartbeat freshness. A second worker can execute the same job and overwrite checkpoints. | `shadow/jobs.py:273–294,304–329`, `compose.yaml:35–58` |
| **High** | **Stale checkpoint reuse.** Fingerprints contain model IDs but omit installed revisions. External subtitles are identified by path alone. Replacing either can silently reuse obsolete results. | `shadow/pipeline.py:115–131,511–528` |
| **High** | **Export integrity gap.** Verification checks only manifest-listed files, but packaging recursively includes additional files. Single-model exports also include `.cache` files excluded from verification. | `shadow/registry.py:50–57,231–236`, `shadow/export.py:102–127,228–267` |
| **Medium** | Offline preflight unnecessarily requires ASR for embedded subtitles and separation models when effects or surround tracks would suffice. It also checks models for completed stages. | `shadow/pipeline.py:51–70,186–195,208–219,487–489` |
| **Medium** | Changing MP4 to MKV, or retrying a full job in dub mode, can publish an obsolete render. Validation selects the first matching movie, while publishing includes both containers. | `shadow/pipeline.py:459–464,556–567` |
| **Medium** | Pause or cancellation can race between `context.check()` and the transition to running, producing a failed job. Late cancellation can also transition to completed. | `shadow/jobs.py:25–37,257–270` |
| **Medium** | Speaker cleanup can eliminate genuine short interjections, even when an explicit speaker count was requested. | `shadow/components/speaker.py:54–82,127–137` |
| **Medium** | LLM translation uses one shared context for an entire eight-line batch. Prompt length is unbounded relative to the 1,024-token context window. Beam and n-gram retry parameters are silently ignored. | `shadow/pipeline.py:301–327`, `shadow/components/llm_translate.py:66,90–105` |
| **Medium** | Both translation backends silently truncate source input to 256 tokens, risking incomplete translations without a quality warning. | `shadow/components/translate.py:106–107,135–139` |
| **Medium** | Test-media manifest updates have no transaction lock. Concurrent imports can lose records. Clip extraction checks zero additional bytes, uses a shared temporary filename and replaces existing clips before validation. | `shadow/test_media.py:324–341,376–377,468–499,545–569` |

**Reproduced in isolated, read-only checks:** With `SHADOW_OFFLINE=1`, the sample downloader invoked a mocked `urlopen()` once. Speaker postprocessing collapsed a 20-second speaker and a separate 0.5-second speaker into one continuous turn.

## 2. CPU/GPU performance and 6 GB VRAM safety

| Area | Assessment |
|---|---|
| **Default translation** | NLLB-600M CT2 INT8 is a sensible baseline. However, eight-line batches, a 2,048-token GPU batch ceiling and retries reaching six beams have no memory-aware adjustment. `shadow/config.py:57–64`, `shadow/pipeline.py:35–36,301–312`, `shadow/components/translate.py:108–112` |
| **Transformers fallback** | **High OOM risk.** Models load without explicit reduced precision or a VRAM budget. The catalog's 1.3B teacher is approximately 5.5 GB before generation buffers and CUDA overhead. `shadow/components/translate.py:123–139`, `config/models.yaml:193–206` |
| **GGUF acceleration** | CUDA defaults to all-layer offload, with CPU fallback only during initialization. Docker explicitly selects the CPU llama.cpp wheel index, so GPU acceleration is not assured. `shadow/components/llm_translate.py:55–61,79–88`, `docker/Dockerfile:24–29` |
| **Diarization** | CPU-only processing loads the entire recording into RAM. Two hours of 16 kHz mono float32 audio alone occupy approximately 439 MiB. Segment-to-turn matching is quadratic in the number of segments and turns. `shadow/components/speaker.py:98–100,132–136`, `shadow/pipeline.py:234–239` |
| **Checkpoint I/O** | Rewriting the complete segment JSON after every synthesized line produces quadratic serialization work. `shadow/pipeline.py:77–80,108–109,348–381` |
| **Memory cleanup** | Sequential component unloading and CUDA cache cleanup are useful safeguards. They cannot prevent peak allocation failures during inference. `shadow/components/base.py:54–63`, `shadow/pipeline.py:39–48,532–536` |

**6 GB verdict:** The lite INT8 configuration is the best starting point. The current implementation does not guarantee safe operation within 6 GB. Compose's `12g` GPU-worker memory limit controls system RAM, not VRAM (`compose.yaml:52–57`).

## 3. Security and dependency hygiene

**Positive controls**

- Loopback-only API exposure, token support, origin checks, non-root containers and dropped capabilities. `compose.yaml:19–26`, `shadow/api.py:25–36`, `docker/Dockerfile:30–35,50–53`.
- Most model revisions are immutable commits, and direct speaker/separation downloads have SHA-256 checksums. `config/models.yaml:10–145,159–186`.

**Remaining concerns**

- API authentication defaults to disabled, and both API and worker receive `HF_TOKEN`. Minimize credential distribution and require authentication for shared installations. `compose.yaml:10–18`, `shadow/api.py:27–30`.
- Four catalog entries use mutable `main` revisions, undermining reproducibility. `config/models.yaml:246,261,276,291`.
- Torch, llama.cpp and bitsandbytes are installed without exact version constraints. Selecting a Torch wheel index does not pin its version. `docker/Dockerfile:20,27–29,44–46`, `requirements/constraints.txt:1`, `requirements/llm.txt:1`, `requirements/train-gpu.txt:1`.
- Export requirements silently fall back to unpinned package names when metadata is unavailable. `shadow/export.py:36–43`.
- Compose does not forward the GPU-layer, LLM-context, compute-type or test-media quota settings consumed by the application. `compose.yaml:10–18`, `shadow/components/llm_translate.py:58,79`, `shadow/components/base.py:37–38`, `shadow/test_media.py:83–93`.

## 4. Top five highest-impact recommendations

| Priority | Action | Expected impact |
|---|---|---|
| **1** | Enforce offline policy centrally across every downloader. Add network-denial tests for dataset sampling and make preflight conditional on required stages. | Reliable offline operation |
| **2** | Introduce transactional job claiming, worker ownership leases, heartbeat-expiry recovery and atomic cancellation handling. | Prevent duplicate execution, corrupted artifacts and concurrent GPU allocations |
| **3** | Implement a dedicated 6 GB inference policy with memory-aware batch sizing, FP16/INT8 selection, bounded GGUF offload and controlled OOM recovery. | Substantially lower GPU failure risk |
| **4** | Include model revisions and subtitle content hashes in checkpoints. Validate and publish only current-run artifacts. Use transactional media updates and incremental segment persistence. | Correct retries, safer storage and faster long-form processing |
| **5** | Export exclusively from verified manifests, reject unexpected files, pin remaining dependencies and model revisions, and smoke-test exported packages in an isolated offline environment. | Reproducible, trustworthy deployment |

**Verification scope:** All Python files under `shadow/` and `desktop/` passed read-only AST parsing. The two isolated behavioral checks above were executed without network access or file writes. The full test suite, Docker builds, dependency vulnerability scanning and physical GPU benchmarks were not run. VRAM assessments are therefore engineering estimates, not measured peak usage.