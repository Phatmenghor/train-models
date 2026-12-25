# Evaluation

Code: `shadow/evaluation/`. Reports are JSON in `data/reports/evaluations/`.

## Automatic metrics
| metric | tool | note |
|---|---|---|
| chrF, BLEU | sacrebleu | character-level BLEU, because Khmer word boundaries are unreliable |
| CER | jiwer | spaces and punctuation ignored |
| DER | own code | missed + false alarm + confusion over reference speech, optimal speaker mapping, no collar |
| audio | `media.audio_stats` + frame levels | peak, RMS, clipping, noise floor and SNR estimate |
| rule checks | `translation_checks` | broken output, not wrong meaning |

Automatic metrics are reported as they are and **never converted into score points**.

## Running
`POST /jobs` type `evaluate`, params `model_id`, `scope` (`movie` default, `translation`, `voice`),
`pass_mark` (default 70), and any of:
- `test_set` (file with `zh`, `km` = reference, optional `hypothesis`) or `dataset` + `version` + `split`.
  Without hypotheses the installed model translates the lines.
- `segments`: a movie job's `segments.json` (rule checks only, no reference).
- `asr`: file with `reference`, `hypothesis`.
- `diarization`: `{"reference": file, "hypothesis": file}` (RTTM or `start,end,speaker` records).
- `audio`: list of WAV files.

Inputs must be inside the data folder.

## Human score (100 points)
| item | points |
|---|---|
| translation | 20 |
| natural_khmer | 20 |
| voice_naturalness | 15 |
| pronunciation | 10 |
| context | 10 |
| emotion | 10 |
| speaker_consistency | 5 |
| sync | 5 |
| background | 5 |

`POST /evaluation/reports/{id}/ratings` with `{"reviewer": "...", "scores": {"translation": 16}}`.
Several reviewers are averaged; a reviewer resubmitting replaces their own value. The `translation` scope
rates translation, natural_khmer and context; `voice` rates voice_naturalness, pronunciation, emotion and
speaker_consistency; both are rescaled to 100.

The report keeps `automatic`, `human` and `incomplete` apart. While anything is incomplete,
`final_score` is null and `passed`/`human_reviewed` are false. Passing needs score >= pass mark and at most
1% of lines missing, non-Khmer or untranslated (`blockers`).

`POST /evaluation/reports/{id}/approve` calls `registry.approve`, only for the same model revision.
Reviewer names are not authenticated: anyone with API access can enter ratings.
