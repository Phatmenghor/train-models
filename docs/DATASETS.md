# Datasets

Code: `shadow/datasets/`. Record layouts are in `CONTRACTS.md`. Working records live in SQLite; frozen
versions live in `data/datasets/<name>/<version>/`.

## Sources
`shadow/datasets/sources.yaml` (`GET /datasets/sources`). Checked 2026-12-25. "License read" means the
statement was seen on the publisher's page or inside the package; it is not legal advice.

| id | content | license | license read | notes |
|---|---|---|---|---|
| ntrex128-zh-km | 1997 aligned zh/km news lines | CC BY-SA 4.0 | yes | checksums pinned; evaluation use |
| opus-qed-km-zh | 29 educational subtitle lines | research only | yes | checksum pinned |
| opus-opensubtitles-km-zh | movie subtitles, 4.6 MB | unspecified | **no** | closest domain; rights unclear |
| alt-parallel | ~20k sentences incl. km, zh | CC BY 4.0 | yes | join by sentence id yourself |
| flores-plus | khm, cmn evaluation set | CC BY-SA 4.0 | yes | gated; manual |
| tico19 | en-km and en-zh only | CC0 | yes | needs pivoting; manual |
| openslr42-khmer-tts | Khmer male TTS, 826 MB | CC BY-SA 4.0 | yes | voice training |
| fleurs | km_kh, cmn speech | CC BY 4.0 | yes | files not inspected; manual |
| aishell1 | Mandarin speech, 14.5 GB | Apache 2.0 | yes | manual |
| common-voice-km | Khmer speech | not checked | **no** | existence/size not confirmed |

**No large, clearly licensed Chinese-Khmer film dialogue corpus was found.** Good movie translation will
need your own reviewed subtitle pairs with documented rights.

Consent: a dataset license is not a speaker's consent to have their voice cloned. Fill `consent` with what
actually permits your use (for OpenSLR 42, the published corpus license); voice records without it are
excluded from versions.

## Workflow
Long steps are jobs (`POST /jobs` with `{"type": ..., "params": ...}`). Paths are relative to the data folder.

1. `dataset_download {"source_id": "ntrex128-zh-km"}` saves to `inputs/sources/<id>/`; interrupted
   downloads resume. Files without a pinned checksum are reported with `checksum_pinned: false`.
2. `dataset_import {"dataset": "films", "path": "inputs/...", "license": "...", "source": "..."}`
   - JSONL, JSON, CSV, TSV, Parquet (training image only). `fields` maps names, e.g. `{"zh": "cn"}`;
     `columns` names the columns of a header-less CSV/TSV.
   - Subtitles (SRT/ASS/VTT): `path` = Chinese, `km_path` = Khmer. Each Khmer event joins the Chinese event it
     overlaps most (at least `min_overlap`, default 0.5). Unmatched lines are dropped. Files must share timing.
   - Line-aligned text: `path` + `km_path`, or a Moses `.zip`.
   - Voice: `"kind": "voice"`, `path` = folder with one metadata table (`audio, text, speaker, consent,
     license, source`), the table itself, or one `.wav`. Audio must be inside that folder (or its `wavs/`).
   - OpenSLR 42 (after unzipping): `path` = `line_index.tsv`, `columns` = `["id","blank","text"]` (look at the
     file first; its layout was not inspected), `speaker_pattern` = `"km[a-z]_(\\d+)_"`, plus `license`,
     `consent`, `source`.
   - `source` defaults to the file name. Set it per film: it drives the split.
3. `dataset_clean {"dataset": "films"}`: Khmer and Chinese Unicode/punctuation normalization (originals kept),
   then validation. `dataset_validate` only validates. Both resume after pause or failure.
4. Review: `GET /datasets/films/records?q=&status=&source=&speaker=&issue=&max_score=&limit=&offset=`,
   `PATCH /datasets/records/{id}` with `{"reviewer": "...", "status": "approved", "km": "..."}`,
   `GET /datasets/films/stats`.
5. `POST /datasets/films/versions` with `{"ratios": [0.8,0.1,0.1], "seed": 13, "require_review": false}`.
6. `POST /datasets/films/versions/v1/export?format=zip|jsonl|csv|tsv`, `GET .../v1/verify`.

## Validation and quality score
Errors (record left out of versions): missing zh/km/text/audio/source/license/consent/speaker, not Chinese,
not Khmer, unreadable or empty audio. Warnings: length ratio, rule flags from `translation_checks`, too
short/long (0.5-20 s), sample rate below 16 kHz, clipping, very quiet, noisy, near duplicate.
Score = 100 - 40 per error - 10 per warning. It detects broken data, **not** translation quality. The length
and noise thresholds are heuristics that have not been tuned on real data.

Exact duplicates (ignoring punctuation and spacing) are excluded. Near duplicates (character n-gram Jaccard
0.8 on both sides, lines of 8+ Khmer trigrams) are only flagged for review.

## Versions
Numbered, never overwritten, SHA-256 per file in `manifest.json`; export refuses a modified version.
All records of one `source` stay in one split; in voice data, sources sharing a speaker are grouped too.
Few sources means uneven ratios, and a split may be empty (listed in `warnings`).
