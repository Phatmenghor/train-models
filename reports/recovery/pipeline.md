# Movie recovery and review, 2026-12-26

## Findings from the original artifacts

The four existing renders decoded successfully according to [the decode log](decode.txt). Their persisted automatic checks still identify timing and translation issues. Late means more than 250 ms after the corresponding transcript cue. The old extraction error on the 15-minute WebM affects the cues themselves.

| Original job | Lines | Overruns | Late | Cut off | Translation flags |
|---|---:|---:|---:|---:|---:|
| real30s_offline | 3 | 1 | 0 | 1 | 1 |
| real120s_offline | 39 | 10 | 26 | 0 | 3 |
| real300s_offline | 96 | 30 | 69 | 0 | 7 |
| d1f67c954d46 | 204 | 45 | 97 | 0 | 8 |

Job d1f67c954d46 completed in 789.44 seconds of recorded stage time. FFprobe showed a 903.736-second video and 897.957-second audio track. The source's first Opus packet starts at 5.738 seconds despite the stream metadata indicating zero. The previous WAV extraction discarded the gap. The original extracted WAV measures 897.9735 seconds. Validation checked the container length and missed this defect.

## Changes and verification

- Extraction now preserves packet timing with [FFmpeg resampling](https://ffmpeg.org/ffmpeg-resampler.html). A fresh network-disabled 16 kHz mono extraction of the WebM measured 903.7185 seconds. Checked actual extract fingerprints against the old job states. The three MP4 clips retain their checkpoints. The 15-minute job invalidates extraction and downstream stages on retry. The original MP4 remains unchanged and still needs a corrected render and human review. Review existing manual edits before reusing legacy transcripts with shifted timing.
- The [audio mixer](https://ffmpeg.org/ffmpeg-filters.html#amix) now retains the dialogue clock even when the background ends early. Validation examines audio and video start times and durations when available, decode failures, silent tracks, timestamp bounds, duplicate cues, missing lines, acceleration, early or late lines and model assignment. An absent model ID in a legacy clip is unverifiable. These checks cannot identify mistranslation, residual Mandarin or incorrect character identities by listening.
- Reassembled the real 30-second clip offline in `data/outputs/recovery30s/` from private copies of the original clips, without invoking inference or modifying the original job. The last line previously ran 3.127 seconds from 28.19 seconds against a 30.03-second boundary. It now runs 2.812 seconds at 1.45× and starts 0.974 seconds early in an unused pause. The resulting MP4 decoded with zero audio/video duration and start deltas, zero clipping and zero cut-off lines. Review the early entry and fast delivery. The first line remains flagged as non-Khmer. All three legacy clips lack per-line model provenance.
- Movie parameter `dual_voice: true` assigns odd S numbers to female VITS and even S numbers to male VITS. This is a deterministic audition by cluster. Human reviewers must confirm casting. The `speaker_models` mapping supplies explicit per-speaker model IDs. The worker groups synthesis by model, loads one at a time, stores the mapping in speakers.json and records the model and cache signature on each clip. Changing one speaker can now reuse unrelated verified clips.
- API changes serialize corrections with job state transitions, reject invalid speed and gain values, check edited Khmer and hide obsolete quality results until validation is rerun.

## Tests

Ran `docker compose run --rm --no-deps test python -m pytest -q tests/test_movie_recovery.py tests/test_core.py tests/test_desktop.py -k "movie or boundary or fingerprint or long_dub"`. All 12 selected tests passed, 57 deselected. Coverage includes delayed packet extraction, keeping the dialogue tail in both mixer modes, selective casting regeneration, concurrent edits, malformed cues, silent audio and missing render detection. Synthetic signals and mock voices are test fixtures only.
