# Khmer voice and dialogue research (2026-12-27)

Web reading only: nothing downloaded, installed or benchmarked. Quality and speed claims are the authors'.
The current default voice (facebook/mms-tts-khm) and the NLLB baseline are CC-BY-NC (non-commercial); the
sengtha female and male VITS voices are CC-BY-SA-4.0.

---

# VoxPocket / Khmer ASR / VoxCPM research (checked 2026-12-27)

Method: public pages, HF API, upstream source. No weights downloaded, nothing installed or run.
All benchmark numbers below are the authors' own claims, not reproduced.

## 1. VoxPocket v6.3
Sources: https://huggingface.co/muyleanging/VoxPocket-v6 , https://huggingface.co/api/models/muyleanging/VoxPocket-v6?blobs=true

- Revision: v6.3 is what the repo's main branch describes (sha 83517d6a0c4d8f8bd104a8f7f30e2d3c522fd44a, modified 2026-12-22). No separate V6.3 repo seen; the refs API returned 401 (gated), so branches/tags are unverified. A separate `muyleanging/VoxPocket-v6-weights` exists (manual gate, licence "other").
- Architecture: fine-tune of openbmb/VoxCPM1.5 (MiniCPM4-0.5B backbone, diffusion-autoregressive, 44.1 kHz AudioVAE). 801,729,856 parameters stored F32 (card says 0.89B).
- Licence: Apache-2.0. Base VoxCPM1.5 and MiniCPM4-0.5B also Apache-2.0 (https://huggingface.co/openbmb/VoxCPM1.5 , https://huggingface.co/openbmb/MiniCPM4-0.5B). Gate terms add: credit "VoxPocket, Ing Muyleang", clone only permitted voices, no impersonation or deception.
- Gated: yes, auto-approved. Needs HF login; form asks name, affiliation, country, intended use, two checkboxes; username and email are shared with the author. Only the user can accept this.
- Files (bytes): model.safetensors 3,206,976,160; audiovae.pth 346,023,712 (PICKLE); tokenizer.json 3,676,778; tokenizer_config.json 4,952; config.json 2,831; special_tokens_map.json 1,632; code/voxcpm/** (~40 .py); voxpocket_long.py 1,048; README.md; figures/; media/*.mp4 5.6 MB. Total 3,562,992,960.
- Custom code: yes. Not `trust_remote_code`; you put the repo's `code/` on sys.path and import a patched VoxCPM. It runs arbitrary repo code. Its contents are gated and were NOT reviewed. Upstream loads .pth with weights_only=True; whether the patched copy does is unverified.
- Sample code (card): snapshot_download; `VoxCPM(voxcpm_model_path=path, enable_denoiser=False, optimize=False)`; `m.generate(text=..., reference_wav_path="v.wav", cfg_value=2.0, inference_timesteps=10)`; sample rate from `m.tts_model.sample_rate` (44100); long text via `generate_long` from voxpocket_long.
  (The HF "Use this model" auto-snippet says 16000 Hz; that is generic and wrong for this model.)
- Dependencies: card lists none beyond the above. Presumably upstream's (https://github.com/OpenBMB/VoxCPM/blob/main/pyproject.toml): Python>=3.10, torch>=2.5, torchaudio, torchcodec, transformers>=4.36.2, einops, inflect, wetext, modelscope, librosa, soundfile, funasr, datasets, gradio, argbind, safetensors, etc. Which the patched code really imports is unverified.
- Languages: Khmer, English, mixed.
- Style: tag in brackets before text. Listed: happy, sad, excited, calm, whispering, angry, surprised, serious news-reader, warm, soft (+ none). NOT listed: worried, romantic, shouting. Audible effect unverified.
- Voice: reference clip 4-10 s, no transcript (needs patched code); or text voice design. No bundled preset voices seen in the file list. The demo mp4 uses the author's own voice; no permission to reuse it is stated.
- Training data: card says 1,256 h; the earlier release says real speech plus speech distilled from VoxCPM2. Speaker consent/provenance not verified.
- Card benchmarks (RTX 5090, bf16): RTF 0.28; 2.0 GB GPU after load, 5.0 GB peak, 6.3 GB RAM peak, 10 s load. Short-clip letter error 2.7% (VoxCPM2 6.5%), long text 3.4%; test set 3 voices, judged by the author's own ASR. Reliable to ~600 letters per call.
- Apple Silicon: the card says nothing about MPS, CPU or M-series. Upstream VoxCPM auto-selects CUDA > MPS > CPU and forces float32 on MPS because bf16/fp16 glitches (https://github.com/OpenBMB/VoxCPM/blob/main/src/voxcpm/model/utils.py). Whether the patched code includes this is unverified. Upstream `optimize=True` is CUDA-only, so keep False.
- Memory on M1 Pro 16 GB: estimate only: float32 weights ~3.55 GB on disk, likely 6-9 GB in use; should fit, not measured. No M1 speed figure found.
- Other runtimes: mlx-audio supports VoxCPM 1.5 (https://voxcpm.readthedocs.io/en/latest/deployment/mlx_audio.html; mlx-audio 0.6.13 needs Python>=3.11, transformers>=5.14). Converting this fine-tune is untested, and the no-transcript patch is not expected to carry over. GGUF: https://github.com/bluryar/VoxCPM.cpp has VoxCPM1.5 base GGUFs; converting the fine-tune unverified.
- Ungated older sibling: https://huggingface.co/muyleanging/VoxPocket-TTS-Khmer (Apache-2.0, same sizes: 3,206,976,160 + 346,023,712). Uses stock upstream VoxCPM, cloning needs clip AND transcript. Card: 3.7% median letter error.

## 2. sengtha/whisper-base-khmer
https://huggingface.co/sengtha/whisper-base-khmer

- Licence CC-BY-SA-4.0 (credit DDD-Cambodia, share-alike). Base openai/whisper-base MIT. Not gated.
- Formats: Transformers safetensors (290,403,936), ONNX (82.4 MB + 208.4 MB), GGML q5_1 (59,707,642). No CTranslate2; card says convert with ct2-transformers-converter.
- Repo total 3.26 GB because of checkpoints (with pickle .pt/.pth/.bin) — fetch only root files.
- Reported: CER 22.8% space-normalised (23.9% raw) on FLEURS km_kh test; ~19% in-domain dev. WER not reported (author calls it meaningless for Khmer). Weak on numbers, names, English.
- Assessment: ~23% CER is too high to judge missing words reliably on its own. Validate first.
- Candidates: PhanithLIM/whisper-small-khmer-ct2 (Apache-2.0, model.bin 248,203,797; card reports 8.9 on FLEURS, labelled CER but typed wer) https://huggingface.co/PhanithLIM/whisper-small-khmer-ct2 ; PhanithLIM/whisper-base-khmer-ct2 (145,217,607, no metric seen) ; seanghay/whisper-small-khmer-v2 (Apache-2.0, 967 MB, WER 0.62 on FLEURS).

## 3. VoxCPM / VoxCPM2
https://huggingface.co/openbmb/VoxCPM2

- VoxCPM2: Khmer is one of 30 listed languages. 2.29B stored BF16 params, 48 kHz, Apache-2.0, ungated. model.safetensors 4,580,080,592 + audiovae.pth 376,951,122 (pickle); total 4.96 GB. Card asks CUDA; ~8 GB VRAM. float32 on MPS would be ~9 GB of weights: risky on 16 GB (estimate).
- VoxCPM1.5 base: card language list is Chinese/English; no Khmer.
- "Khmer fine-tunes" sumnim/VoxCPM2-Khmer, ravuthz/VoxCPM2-khmer, reaksmeydev/VoxCPM2-khmer: model.safetensors and audiovae.pth SHA-256 are IDENTICAL to openbmb/VoxCPM2. They are copies, not fine-tunes.
- phannetpov/voxcpm2-khmer: no weights listed. Mariya987 LoRA: manual gate, not examined.
- Quantised VoxCPM2: aufklarer/voxcpm2-mlx-int8 (2.95 GB); cstr/voxcpm2-GGUF q8_0 (2.83 GB), q4_k (1.69 GB). Khmer quality and runtime on M1 unverified. llama.cpp-omni figure in upstream README: RTF ~1.76 (Q8_0, M4 Pro).

## Downloads to test on M1 Pro 16 GB (all from huggingface.co)
1. muyleanging/VoxPocket-v6 (gated): model.safetensors 3.21 GB, audiovae.pth 346 MB, tokenizer.json 3.7 MB, 3 small JSON, code/, voxpocket_long.py: ~3.56 GB.
2. ASR: sengtha root model.safetensors 290 MB + tokenizer/config files ~6 MB; plus PhanithLIM/whisper-small-khmer-ct2 ~250 MB as second judge.
3. Optional VoxCPM2: openbmb/VoxCPM2 4.96 GB (or int8 MLX 2.95 GB).
4. Python packages from PyPI (torch etc.); sizes not verified.
5. An authorised 4-10 s reference clip per voice (not a download from these repos).


---

# Khmer dubbing research (checked 2026-12-27, web pages only; nothing downloaded or tested)

Labels: [S] = stated on the linked page. [I] = my inference. [U] = unverified.
Pages were read through a summarising fetch tool: re-check any licence on the page before shipping.

## 1. Spoken Khmer, pronouns, particles, dubbing practice

### Sourced rules
Grammar:
- Drop subject pronouns when context is clear; colloquial Khmer often drops them. [S] https://en.wikipedia.org/wiki/Khmer_language
- Topic first, then comment. No copula before predicate adjectives (zero copula). [S] same
- Among intimates, kin terms, names and nicknames replace pronouns, including "I". [S] same
- Literary markers (possessive nɨj, adjective marker dɑː) are rare in speech; royal/religious Sanskrit-Pali words belong to those registers. [S] same
- ពុំ is literary/very formal; use មិន...ទេ or អត់; colloquially the final ទេ may be dropped. [S] https://en.wikipedia.org/wiki/Khmer_grammar
- Yes/no question: final ទេ. Wh-word stays in place (no fronting). [S] same
- តើ opens formal questions, so avoid it in casual dialogue [I]. [S for "formal"] https://en.wikibooks.org/wiki/Cambodian_Language/Grammar

Pronouns by relationship:
| Term | Use | Source |
|---|---|---|
| ខ្ញុំ | polite "I" to elder or same age | Wikibooks |
| អញ / ឯង | very casual or rude I/you: close friends, anger; ឯង to juniors | Wikibooks |
| គ្នា | "I" among same age | Wikibooks |
| លោក / លោកស្រី | formal you (man / woman) | Wikibooks, MSU |
| បង ↔ អូន/ប្អូន | older ↔ younger; also male ↔ female partners | Wikipedia grammar |
| ពូ / មីង | man / woman about a parent's age | Wikipedia grammar, MSU |
| អ៊ុំ | older than one's parents | MSU |
| តា / យាយ | grandfather's / grandmother's age | MSU |
| ក្មួយ | someone about one's child's age | MSU |
| លោកគ្រូ / អ្នកគ្រូ | male / female teacher | MSU |
| គាត់ | polite he/she | Wikibooks |
| គេ | unknown people | Wikibooks |
| វា | child, inferior, animal; insulting for other people | Wikibooks |
| នាង | polite "she/you" to a younger woman | Wikibooks |
MSU: https://openbooks.lib.msu.edu/basickhmer/chapter/addressing-people-in-cambodia/
Wikibooks: https://en.wikibooks.org/wiki/Cambodian_Language/Grammar

Particles and responses:
- បាទ (male speaker) / ចាស (female speaker) acknowledge; often omitted with friends and family; a superior may drop them. [S] Wikibooks
- ផង: softens a request ("please"); also "too/also". [S] https://en.wiktionary.org/wiki/%E1%9E%95%E1%9E%84
- សិន: end particle, "do this first / for a moment". [S] https://en.wiktionary.org/wiki/%E1%9E%9F%E1%9E%B7%E1%9E%93
- ហើយ: completed action. ណែ: listed as a final particle. [S] https://www2.nict.go.jp/astrec-att/member/mutiyama/ALT/Khmer-annotation-guideline.pdf
- ណា (softening/insisting), ចុះ (suggestion/"then"), ហ្ន៎, ហ្មង (emphasis): [U] No source found for the particle senses (Wiktionary ណា shows only where/which/any; ចុះ only "descend"). Have a native speaker confirm before encoding.

### Dubbing practice (thin evidence)
- 2016: Sunday Video handled about 80-90% of foreign TV/film, with five dubbers; 2-3 voices could cover dozens of roles, men sometimes voicing children. It also censored content. Dated; do not treat as a quality standard. [S] https://theworld.org/stories/2016/08/02/behind-scenes-cambodia
- Chinese dramas are dubbed in Phnom Penh studios; the article gives no process detail. [S] https://www.chinadaily.com.cn/a/202504/17/WS68009a90a3104d9fd381ffb1.html
- Not found [U]: any published Khmer guideline on lip sync, timing, script adaptation or casting. Phnom Penh Post pages returned 403 / did not resolve and were not read.

### Prompt block (draft; needs native-speaker review)
```
You adapt Mandarin film dialogue into spoken Cambodian Khmer for dubbing.
INPUT per line: speaker, listener, relationship (who is older/senior), mood, scene context, seconds available.
- Write what a person would say aloud, not what a subtitle would print.
- Choose self/listener words from the CHARACTER TABLE and keep them for the whole film,
  changing only when the relationship or mood changes.
- Omit the subject when it is obvious.
- Casual speech: no តើ, no ពុំ, no literary words. Negate with មិន...ទេ or អត់ (...ទេ).
- Older/younger: បង / អូន. Parent's generation: ពូ / មីង; older than parents: អ៊ុំ; grandparents: តា / យាយ.
- អញ / ឯង only for close intimates or hostility. វា never for a respected person.
- បាទ for male, ចាស for female, only when politely answering or acknowledging.
- ផង to soften a request; សិន for "first / for now"; at most one or two particles per line.
- Court or period drama: formal address; royal vocabulary only for royalty.
- Keep it short enough to say in the time given. Output Khmer only.
```
Put the character table (name, gender, age, self-word per listener) in the prompt; do not let the model guess it line by line. [I]

## 2. Local translation / rewrite models (16 GB M1 Pro)
| Model | Khmer on card | Licence | GGUF size | URL |
|---|---|---|---|---|
| Hy-MT2-1.8B (current) | yes | Apache-2.0 [U for 1.8B; verified on 7B] | not checked | https://github.com/Tencent-Hunyuan/Hy-MT2 |
| Hy-MT2-7B | yes (km) | Apache-2.0 | Q4_K_M 4.62, Q6_K 6.16, Q8 7.98 GB | https://huggingface.co/tencent/Hy-MT2-7B-GGUF |
| Gemma-SEA-LION-v3-9B-IT | yes | card says MIT; Gemma 2 base, so Gemma terms likely also apply [I] | Q4_K_M 5.76, Q6_K 7.59 GB | https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT-GGUF |
| Sailor2-8B-Chat | yes | Apache-2.0 | about 5.2 GB Q4_K_M (Ollama listing, search result only [U]); community GGUF | https://huggingface.co/sail/Sailor2-8B-Chat , https://ollama.com/library/sailor2:8b |
| SeaLLMs-v3-7B-Chat | yes (Flores chrF into Khmer 27.3 vs Qwen2-7B 19.26) | custom SeaLLMs terms; one third-party page calls it non-commercial [U] | not checked | https://huggingface.co/SeaLLMs/SeaLLMs-v3-7B-Chat |
| Gemma-SEA-LION-v4-27B-IT | yes | card read says MIT; a search result says Gemma Terms (conflict) | Q4_K_M 16.5 GB: does not fit | https://huggingface.co/aisingapore/Gemma-SEA-LION-v4-27B-IT-GGUF |
| SEA-LION v4.5 E2B; v4 4B-VL, 8B-VL (Qwen/Gemma) | NOT listed | MIT on cards read (a search result says Apache for E2B) | E2B Q4_K_M 3.43 GB | https://huggingface.co/aisingapore/Gemma-SEA-LION-v4.5-E2B-IT-GGUF , https://huggingface.co/aisingapore/Qwen-SEA-LION-v4-8B-VL |
| Qwen3.5-9B | [U] "201 languages", Khmer not named | Apache-2.0 | Q4_K_M 6.17 GB (bartowski) | https://huggingface.co/Qwen/Qwen3.5-9B , https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF |
| Gemma-4-12B-it | [U] 140+ pretraining languages, Khmer not named | Apache-2.0 | not checked | https://huggingface.co/google/gemma-4-12b-it |
| TranslateGemma-4B | km only in the English->Khmer synthetic-data list (Tables B/6) | Gemma terms | community GGUFs, size not checked | https://arxiv.org/abs/2601.09012 , https://huggingface.co/google/translategemma-4b-it |

Notes:
- "Khmer listed" says nothing about natural spoken register. No Khmer comparison of these models was found; SEA-HELM reportedly has no Khmer yet [U].
- Hy-MT2 has documented context, glossary, style and preference prompt templates (GitHub page above): use these for the character table and register rules.
- HY-MT1.5's page lists no licence; older Hunyuan-MT terms were not checked. Verify LICENSE.txt for the exact Hy-MT2 file in use.
- Load translator and TTS one after the other, not together [I].

## 3. Local Khmer TTS
| Model | Khmer | Voices / expression | Licence | Size | URL |
|---|---|---|---|---|---|
| VoxPocket-TTS-Khmer (VoxCPM1.5 fine-tune) | yes; self-reported 3.7-4.3% letter error | voice design, cloning, style tags (whisper, angry, happy, surprised, sad, excited, calm) | Apache-2.0 | ~0.89B params; file size not stated | https://huggingface.co/muyleanging/VoxPocket-TTS-Khmer |
| VoxCPM2 | yes (30 languages); project's internal CER 2.05% | voice design, cloning, free-text style; varies run to run; LoRA fine-tuning | Apache-2.0 | 2B; MLX 4-bit 2.30, 8-bit 3.23, bf16 4.96 GB | https://huggingface.co/openbmb/VoxCPM2 , https://github.com/OpenBMB/VoxCPM , https://huggingface.co/mlx-community/VoxCPM2-4bit |
| Lykheang/khmer_vits_tts_v1 | yes | 10 speakers (4 F, 4 M labelled, 2 unlabelled); no emotion | model CC BY-SA 4.0, code MIT | 39.7M generator params | https://huggingface.co/Lykheang/khmer_vits_tts_v1 |
| kh-tts "Bopha" (Piper VITS) | yes | 1 female; no emotion | CC BY-SA 4.0 | not stated | https://huggingface.co/sethartykun/kh-tts-bopha |
| facebook/mms-tts-khm | yes | speaker count not stated | CC-BY-NC 4.0 (non-commercial) | 36.3M params | https://huggingface.co/facebook/mms-tts-khm |
| khmerttsopensource/khmer-tts (MMS fine-tune) | yes | 1 speaker | CC-BY-NC 4.0 | 83M params | https://huggingface.co/khmerttsopensource/khmer-tts |
| Katha / Katha Lite | planned, NOT released | - | TBD | - | https://huggingface.co/muyleanging/Katha-TTS-Khmer |
| XTTS-v2 / F5-TTS | Khmer [U] | cloning | non-commercial weights | - | https://github.com/swivid/f5-tts |
| Kokoro-82M | Khmer [U] | preset voices | Apache-2.0 | 82M | (search result only) |

Data: OpenSLR 42, CC BY-SA 4.0, lists only km_kh_male.zip (826 MiB) https://www.openslr.org/42/ . kh-tts calls its speaker 6753 from that set female: check by listening.
facebook/mms-tts-kxm is Northern Khmer, a different language.

Speed on Apple Silicon:
- VoxCPM2 MLX card: 4-bit 0.90x, 8-bit 0.85x, bf16 0.48x (above 1 = faster than real time, so all are slower); chip not confirmed. https://huggingface.co/mlx-community/VoxCPM2-4bit
- llama.cpp-omni Q8 on M4 Pro: RTF about 1.76 (slower than real time). Expect worse on M1 Pro [I].
- VoxPocket on M1/MPS: not documented [U]. Its page shows both 44.1 kHz and a 16 kHz save snippet: check the sample rate.
- The mlx-community card does not name Khmer: verify Khmer works through mlx-audio.

## Recommendations
1. Add the sourced rules plus a fixed per-film character/pronoun table to the prompt; have a native speaker check the unsourced particles.
2. A/B test Hy-MT2-7B Q4_K_M (with context/style templates) against a rewrite pass by SEA-LION v3 9B or Sailor2-8B on held-out lines, judged by a native speaker.
3. Try VoxPocket-TTS-Khmer first (Khmer-tuned, style tags), VoxCPM2 second; keep Lykheang 10-speaker VITS as the fast fallback. Design original voices; clone a real person only with permission. If the app is ever distributed, replace any CC-BY-NC MMS voice.
