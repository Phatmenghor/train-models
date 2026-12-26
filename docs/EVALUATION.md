# Evaluation

Code: `shadow/evaluation/`. Reports are JSON in `data/reports/evaluations/`.

## Automatic metrics
| metric | tool | note |
|---|---|---|
| chrF, BLEU | sacrebleu | character-level BLEU, because Khmer word boundaries are unreliable |
| CER | jiwer | spaces, punctuation and zero-width characters ignored |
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

Inputs must be inside the data folder. A report records the `split` it was scored on (from `split`, or from a
file named `train.jsonl`/`validation.jsonl`/`test.jsonl`); a training-split score cannot pass.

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

### Rating sheets (line by line)
For a native Khmer reviewer who works in a spreadsheet:

1. `POST /evaluation/reports/{id}/sheet` with `{"limit": 50, "seed": 13, "show_reference": false}` writes
   `outputs/ratings-<id>.csv` (UTF-8): one row per line with Chinese, the Khmer being judged, speaker, times
   and the audio/movie paths under the data folder. Long reports are sampled. The reference translation is
   hidden unless asked for.
2. Fill the columns `<item> (0-<max>)`. Each line is rated on the items of the report's scope;
   `speaker_consistency` and `background` are rated once, on the `overall` row. Listen to the listed files:
   the sheet does not embed audio.
3. `POST /evaluation/reports/{id}/sheet/ratings` with `{"reviewer": "...", "path": "inputs/filled.csv"}`.

The reviewer's score for an item is the mean over all lines and counts only when **every** exported line has
it; otherwise it is listed in `partly_rated` and ignored. Line scores and comments are kept in the database.
Items that need sound are left out when the report has no audio, so a movie-scope report needs `segments`
from a dubbing job to be completed. Lines come from `test_set`/`dataset`, `segments`, or `audio`.

`POST /evaluation/reports/{id}/ratings` with `{"reviewer": "...", "scores": {"translation": 16}}`.
Several reviewers are averaged; a reviewer resubmitting replaces their own value. The `translation` scope
rates translation, natural_khmer and context; `voice` rates voice_naturalness, pronunciation, emotion and
speaker_consistency; both are rescaled to 100.

The report keeps `automatic`, `human` and `incomplete` apart. While anything is incomplete,
`final_score` is null and `passed`/`human_reviewed` are false. Passing needs score >= pass mark and at most
1% of lines missing, non-Khmer or untranslated (`blockers`).

`POST /evaluation/reports/{id}/approve` calls `registry.approve`, only for the same model revision.
Reviewer names are not authenticated: anyone with API access can enter ratings.
