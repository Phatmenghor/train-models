# Training Readiness

Shadow AI Studio · 2026-12-26T16:53:19+07:00 · Generated from project_status.json

| Dataset | Train | Validation | Test | Manifest license | Bad files |
| --- | --- | --- | --- | --- | --- |
| alt-zh-km/v1 | 18066 | 1004 | 1003 | CC-BY-4.0 | 0 |
| alt-zh-km/v2 | 18094 | 1005 | 1005 | CC-BY-4.0 | 0 |
| fleurs-cmn-smoke/v1 | 0 | 0 | 12 | CC-BY-4.0 | 0 |
| fleurs-km-smoke/v1 | 0 | 0 | 12 | CC-BY-4.0 | 0 |
| ntrex128-zh-km/v1 | 0 | 0 | 1989 | CC-BY-SA-4.0 | 0 |
| ntrex128-zh-km/v2 | 0 | 0 | 1996 | CC-BY-SA-4.0 | 0 |
| openslr42-smoke/v1 | 15 | 5 | 0 | CC-BY-SA-4.0 | 0 |
| smoke-zh-km/v1 | 70 | 17 | 0 | CC-BY-4.0 | 0 |

ALT is parallel news. NTREX and the two FLEURS samples are held out for testing. OpenSLR 42 is a male speech sample with no independent test split. No commercial dialogue or speaker rights attestation has been entered.

Two CPU LoRA optimizer steps on smoke-zh-km/v1 resumed after step 1. 288 tensors changed between checkpoints. Final validation loss 4.4760. A merged export reloaded and generated text. The tiny validation set cannot demonstrate improvement. See data/checkpoints/recovery-lora and reports/recovery/training.json. The GPU greeting smoke test used three steps and 2,016 MiB peak reserved VRAM. No full-scale training or promotion took place.

Keep data/checkpoints/recovery-lora intact for resume. Transfer it separately with all binary weights and optimizer state. The metadata archive alone cannot resume training. Version-specific rights controls are present. Approval is still outstanding.
