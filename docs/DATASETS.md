# Datasets

Code: `shadow/datasets/`. Record layouts are in `CONTRACTS.md`. Working records live in SQLite; frozen
versions live in `data/datasets/<name>/<version>/`.

## Sources
`shadow/datasets/sources.yaml` (`GET /datasets/sources`). Checked 2026-12-25. "License read" means the
statement was seen on the publisher's page or inside the package; it is not legal advice.

| id | content | license | license read | notes |
|---|---|---|---|---|
| ntrex128-zh-km | 1997 aligned zh/km news lines | CC BY-SA 4.0 | yes | checksums pinned; keep as test set |
| alt-parallel | about 20k Wikinews sentences incl. km, zh | CC BY 4.0 | yes | checksum pinned; zip imports directly |
| opus-qed-km-zh | 29 educational subtitle lines | research only | yes (in package) | checksum pinned |
| opus-opensubtitles-km-zh | movie subtitles, 4.6 MB | unspecified | **no** | closest domain; rights unclear |
| flores-plus | khm, cmn evaluation set | CC BY-SA 4.0 | yes | gated; manual; publisher says not for training |
| tico19 | en-km and en-zh | CC0 | yes | no direct zh-km file; needs pivoting |
| openslr42-khmer-tts | Khmer male TTS, 826 MB | CC BY-SA 4.0 | yes | can be sampled |
| fleurs | km_kh, cmn_hans_cn speech | CC BY 4.0 | yes | can be sampled |
| aishell1 | Mandarin speech, 14.5 GB | Apache 2.0 | yes | manual |
| common-voice-km | Khmer speech | not checked | **no** | existence/size not confirmed |

The download URLs answered on 2026-12-25. The two OPUS web pages (opus.nlpl.eu) refused connections that day;
their file server worked.

**No large, clearly licensed Chinese-Khmer film dialogue corpus was found.** Good movie translation will
need your own reviewed subtitle pairs with documented rights.

Consent: a dataset license is not a speaker's consent to have their voice cloned. Fill `consent` with what
actually permits your use (for OpenSLR 42, the published corpus license); voice records without it are
excluded from versions.

## Workflow
Long steps are jobs (`POST /jobs` with `{"type": ..., "params": ...}`). Paths are relative to the data folder.

1. `dataset_download {"source_id": "ntrex128-zh-km"}` saves to `inputs/sources/<id>/`; interrupted
   downloads resume. Files without a pinned checksum are reported with `checksum_pinned: false`.
   With `limit` (at most 500) a speech source that supports it fetches only that many recordings into
   `inputs/sources/<id>/sample-.../` (`metadata.jsonl`, `wavs/`), ready to import:
   `{"source_id": "fleurs", "language": "km_kh", "limit": 12}` or
   `{"source_id": "openslr42-khmer-tts", "limit": 20}` (four speakers).
2. `dataset_import {"dataset": "films", "path": "inputs/...", "license": "...", "source": "..."}`
   - JSONL, JSON, CSV, TSV, Parquet (training image only). `fields` maps names, e.g. `{"zh": "cn"}`;
     `columns` names the columns of a header-less CSV/TSV.
   - Subtitles (SRT/ASS/VTT): `path` = Chinese, `km_path` = Khmer. Each Khmer event joins the Chinese event it
     overlaps most (at least `min_overlap`, default 0.5). Unmatched lines are dropped. Files must share timing.
   - Line-aligned text: `path` + `km_path`, or a Moses `.zip`.
   - ALT corpus zip: `path` only; `source` is `alt-<article>`; `articles` keeps the first N.
   - ASR test audio: `"kind": "asr"`, same layout as voice; needs `audio, text, license, source` but no
     speaker or consent, so it cannot be used to train a voice. Text may be Khmer or Chinese.
   - Voice: `"kind": "voice"`, `path` = folder with one metadata table (`audio, text, speaker, consent,
     license, source`), the table itself, or one `.wav`. Audio must be inside that folder (or its `wavs/`).
   - OpenSLR 42 (after unzipping): `path` = `line_index.tsv`, `columns` = `["id","blank","text"]` (look at the
     files are `khm_<speaker>_<number>.wav`, the text is the last column), `speaker_pattern` = `"(kh[a-z]_\\d+)_"`, plus `license`,
     `consent`, `source`.
   - `source` defaults to the file name. Set it per film: it drives the split.
3. `dataset_clean {"dataset": "films"}`: Khmer and Chinese Unicode/punctuation normalization (originals kept),
   then validation. `dataset_validate` only validates. Both resume after pause or failure.
4. Review: `GET /datasets/films/records?q=&status=&source=&speaker=&issue=&max_score=&limit=&offset=`,
   `PATCH /datasets/records/{id}` with `{"reviewer": "...", "status": "approved", "km": "..."}`,
   `GET /datasets/films/stats`.
5. `POST /datasets/films/versions` with `{"ratios": [0.8,0.1,0.1], "seed": 13, "require_review": false}`.
   Add `"holdout": ["ntrex128-zh-km/v2"]` to drop every line whose Chinese or Khmer text (ignoring spacing
   and punctuation) occurs in that test version. It does not catch paraphrases. Use `[0,0,1]` to freeze a
   test set.
6. `POST /datasets/films/versions/v1/export?format=zip|jsonl|csv|tsv`, `GET .../v1/verify`.

## Validation and quality score
Errors (record left out of versions): missing zh/km/text/audio/source/license/consent/speaker, not Chinese,
not Khmer (under 20% Khmer letters; 20-60% is only the warning `much_non_khmer`), unreadable or empty audio. Warnings: length ratio, rule flags from `translation_checks`, too
short/long (0.5-20 s), sample rate below 16 kHz, clipping, very quiet, noisy, near duplicate.
Score = 100 - 40 per error - 10 per warning. It detects broken data, **not** translation quality. The length
and noise thresholds are heuristics that have not been tuned on real data.

Exact duplicates (ignoring punctuation and spacing) are excluded. Near duplicates (character n-gram Jaccard
0.8 on both sides, lines of 8+ Khmer trigrams) are only flagged for review.

## Versions
Numbered, never overwritten, SHA-256 per file in `manifest.json`; export refuses a modified version.
All records of one `source` stay in one split; in voice data, sources sharing a speaker are grouped too.
Few sources means uneven ratios, and a split may be empty (listed in `warnings`).

## Local lab data
Created under `data/` (not in Git) from the sources above; rebuild with the same jobs.

| dataset/version | content | use |
|---|---|---|
| ntrex128-zh-km/v2 | NTREX-128, 1996 lines, test only (v1 is superseded) | translation test |
| alt-zh-km/v2 | ALT 18094/1005/1005, NTREX lines held out (v1 is superseded) | news-domain training data |
| smoke-zh-km/v1 | first 10 ALT articles | **training smoke test only** |
| fleurs-cmn-smoke/v1 | 12 Mandarin clips, test only | ASR smoke test |
| fleurs-km-smoke/v1 | 12 Khmer clips, test only | ASR/voice smoke test |
| openslr42-smoke/v1 | 20 Khmer clips, 4 speakers | voice pipeline smoke test |

ALT attribution: translations (c) NICT, CC BY 4.0, from English Wikinews (CC BY 2.5); cite Riza et al. 2016.
NTREX: CC BY-SA 4.0, Microsoft. FLEURS: CC BY 4.0, Google. OpenSLR 42: CC BY-SA 4.0, Google.
ALT and NTREX are news text, not film dialogue. The FLEURS `asr` sets carry no `consent`, so the ASR trainer
(which requires it) will not train on them; they are for testing.

Audio with reference transcripts: `data/datasets/<set>/v1/test.jsonl` (`train.jsonl` and `validation.jsonl`
for openslr42) with the clips in the `audio/` folder beside it.
