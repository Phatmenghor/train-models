# Model Registry

Shadow AI Studio · 2026-12-26T16:53:19+07:00 · Generated from project_status.json

| Model | MiB | Adapter | Declared license | Checksum |
| --- | --- | --- | --- | --- |
| asr-whisper-base | 141.04 | faster-whisper | MIT | True |
| asr-whisper-small | 463.69 | faster-whisper | MIT | True |
| asr-whisper-medium | — | faster-whisper | MIT | — |
| asr-whisper-large-v3 | — | faster-whisper | MIT | — |
| asr-whisper-large-v3-turbo | 1546.54 | faster-whisper | MIT | True |
| mt-m2m100-418m | 931.84 | ct2-translation | MIT | True |
| mt-nllb-600m | 617.37 | ct2-translation | CC-BY-NC-4.0 | True |
| mt-m2m100-418m-base | 1851.97 | hf-translation | MIT | True |
| mt-nllb-600m-base | — | hf-translation | CC-BY-NC-4.0 | — |
| mt-hymt2-1.8b-gguf | 1080.62 | llama-translation | Apache-2.0 | True |
| tts-mms-khm | 138.53 | vits | CC-BY-NC-4.0 | True |
| spk-diarization | 32.69 | sherpa-diarization | MIT (segmentation), Apache-2.0 (embedding) | True |
| sep-spleeter | 50.05 | sherpa-separation | MIT (Spleeter) | True |
| mt-nllb-1.3b-base | — | hf-translation | CC-BY-NC-4.0 | — |
| tts-khm-female-vits | 109.39 | vits-onnx-graphemes | CC-BY-SA-4.0 | True |
| asr-whisper-small-base | 926.37 | hf-whisper | Apache-2.0 | True |
| tts-khm-male-vits | 138.54 | vits | CC-BY-SA-4.0 | True |
| tts-khm-multispeaker-vits | — | vits | CC-BY-SA-4.0 | — |
| tts-khm-voxpocket | — | voxcpm | Apache-2.0 | — |
| tts-khm-voxcpm2 | — | voxcpm | Apache-2.0 | — |

Licenses above come from the catalog. See cards.json for publisher checks. Missing or conflicting metadata requires review. The five individual baseline ZIPs passed independent offline checksum and inference tests. No custom package is approved. The combined size target remains experimental.

## Installed Windows revisions

Full file hashes, sizes, download commands and ONNX source URLs are in the private inventory.json. All 13 model manifests passed.

- asr-whisper-base Systran/faster-whisper-base ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66 data/models/asr-whisper-base/ebe41f70d5b6 147886409 bytes
- asr-whisper-large-v3-turbo deepdml/faster-whisper-large-v3-turbo-ct2 4df90f75321148c3a29a9e2351b7ddf8f5b115a8 data/models/asr-whisper-large-v3-turbo/4df90f753211 1621669956 bytes
- asr-whisper-small Systran/faster-whisper-small 536b0662742c02347bc0e980a01041f333bce120 data/models/asr-whisper-small/536b0662742c 486215847 bytes
- asr-whisper-small-base openai/whisper-small 973afd24965f72e36ca33b3055d56a652f456b4d data/models/asr-whisper-small-base/973afd24965f 971367937 bytes
- mt-hymt2-1.8b-gguf tencent/Hy-MT2-1.8B-GGUF 6c541cd9ceb0f6ae60efb2c29fb597a498203db1 data/models/mt-hymt2-1.8b-gguf/6c541cd9ceb0 1133107665 bytes
- mt-m2m100-418m michaelfeil/ct2fast-m2m100_418M 06bd83294674f3737eb929e501aa5beafaa229d8 data/models/mt-m2m100-418m/06bd83294674 977108136 bytes
- mt-m2m100-418m-base facebook/m2m100_418M 55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636 data/models/mt-m2m100-418m-base/55c2e61bbf05 1941931012 bytes
- mt-nllb-600m JustFrederik/nllb-200-distilled-600M-ct2-int8 302d78f00e6fdb50a1064059df7c392b735e9d05 data/models/mt-nllb-600m/302d78f00e6f 647356553 bytes
- sep-spleeter direct ONNX URLs in config/models.yaml spleeter-int8 data/models/sep-spleeter/spleeter-int 52477733 bytes
- spk-diarization direct ONNX URLs in config/models.yaml pyannote3-campplus data/models/spk-diarization/pyannote3-ca 34274052 bytes
- tts-khm-female-vits sengtha/khmer-tts-female-v2 c6fde511a839c4f20cdce96e2a35735d493030d2 data/models/tts-khm-female-vits/c6fde511a839 114701943 bytes
- tts-khm-male-vits sengtha/khmer-tts-male-v2 825c36a81ea979ff9e03ed14427de2c08d201e90 data/models/tts-khm-male-vits/825c36a81ea9 145267210 bytes
- tts-mms-khm facebook/mms-tts-khm d10bc04c97208d31fa61cf46074c02f12f887534 data/models/tts-mms-khm/d10bc04c9720 145262056 bytes
