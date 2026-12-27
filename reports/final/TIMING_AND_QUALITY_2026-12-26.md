# Timing and dubbing quality correction / ការកែតម្រូវពេលវេលា និងគុណភាពបញ្ចូលសំឡេង

Date: 2026-12-26. This supersedes the movie quality figures in `FINAL_REPORT.md`.

## ខ្មែរ (សង្ខេប)

- **ពេលវេលាដែលបានរាយការណ៍ពីមុនមិនត្រឹមត្រូវ**៖ Whisper ដាក់ពាក្យដំបូងនៃបន្ទាត់ជាច្រើននៅចុងសំឡេងមុន (បន្ទាត់ទី ១ លាតសន្ធឹង ៨០ វិនាទី) ដូច្នេះសំឡេងខ្មែរចាក់មុនពេលយ៉ាងឆ្ងាយ ហើយការត្រួតពិនិត្យស្វ័យប្រវត្តិមិនបានរកឃើញ។ បានកែហើយ។
- **លទ្ធផល "៣០ វិនាទី គ្មានការព្រមាន" គឺជាការប្រឌិត**៖ ឃ្លាតែមួយជាអក្សរ "字幕by索兰娅" ដែល Whisper បង្កើតឡើង។ ផ្នែកនោះគ្មានការសន្ទនាទេ។
- **កំណែល្អបំផុត (កែដោយ AI)** លើភាពយន្ត ១៥ នាទី៖ ១៧៨ បន្ទាត់ គ្មានការព្រមានស្វ័យប្រវត្តិ។ **មិនទាន់មានអ្នកនិយាយភាសាខ្មែរពិនិត្យទេ**។
- **កំណែម៉ូដែលក្នុងម៉ាស៊ីនសុទ្ធ**៖ នៅមានការយឺត ៥, លើសពេល ៨, បង្កើនល្បឿន ១០ ហើយការបកប្រែនៅខុសច្រើន។
- **បញ្ហាដែលនៅសល់**៖ ការស្គាល់សំឡេងចិនខុសច្រើន, សំឡេង TTS រាបស្មើគ្មានអារម្មណ៍, និងសំឡេងចិនដើមលេចចេញខ្លះ។

## What was wrong

| Finding | Effect | Fix |
|---|---|---|
| Whisper pinned a line's first word to the previous speech | Dub played up to 73 s early; hidden from every check | `move_displaced_words` (VAD-verified), `shadow/components/asr.py` |
| Zero-length repeated lines (old #169, #170) | Two invented lines, one in silence | `merge_degenerate_repeats` |
| Subtitle-credit hallucination | The 30 s "0 warnings" clip was entirely invented | Credit lines dropped |
| Stretched lines hid untranscribed speech | Missing dialogue | Repair now runs before the missed-speech pass |
| Context prompt made Hy-MT2 echo Chinese | Lines left unvoiced | Extra retry without context; an empty result never wins |
| Khmer repeat sign ៗ sent to the voice | Garbled syllables | `expand_repetition` |
| Manual edits lost or misapplied after re-timing | Corrections dropped | `keep_corrections` matches text, then overlap |

## 15-minute movie, before and after

| Run | Lines | Delayed | Overrun | Accelerated | Note |
|---|---|---|---|---|---|
| Previous report (`eb083cd4c802`) | 175 | 2 | 2 | 25 | Timestamps were wrong, so not comparable |
| Fixed timing, NLLB | 179 | 12 | 11 | 16 | Honest baseline; some catastrophic mistranslations |
| Fixed timing, Hy-MT2 + name glossary (local) | 178 | 5 | 8 | 10 | Best local-only result |
| AI-edited, shortened, Spleeter | 178 | 0 | 0 | 0 | Automated checks only |

The AI-edited text is shorter than the first machine draft in places. A native speaker must confirm
that no meaning was lost. Spleeter replaces the ducked original track in that version.

Other clips (local only, not AI-edited): 2 min, 4 lines, 0 warnings. 5 min, 41 lines, 3 delayed,
3 overruns, 4 accelerated. 30 s: no speech, so the job now fails with that message.

## Independent review

- **Codex CLI**: reviewed all 175 dialogue rows (50 likely ASR errors, 128 Khmer problems) and the code diff (5 defects, all fixed with tests or guards).
- **Antigravity CLI**: reviewed the same rows (54 ASR, 115 Khmer) and listened to a 40 s excerpt. It reported Mandarin bleed (mostly removed by Spleeter; one short burst remained near 3:59-4:00) and the ៗ garble. The excerpt was not re-heard after the ៗ fix.
- **Not done**: full-length listening, visual review, native Khmer evaluation.

## Outputs

- `data/macos-preview/outputs/spring_15min_best_ai_edited/movie_khmer.mp4`
- `data/macos-preview/outputs/spring_15min_local_only/movie_khmer.mp4`

They were rendered in an isolated copy of the data folder, so earlier renders and jobs are unchanged
and these two do not appear as jobs in the dashboard.

## Remaining

1. Mandarin ASR: `whisper-small` causes most meaning errors. `whisper-large-v3-turbo` is not installed on this Mac (about 1.6 GB).
2. Default translator is still NLLB (CC-BY-NC, not for commercial use). Hy-MT2 did much better here but needs `INSTALL_LLM=1` in Docker.
3. Voices are flat; there is no emotional or per-character synthesis.
4. Native Khmer review, commercial corpus and voice rights, and full training remain blocked.

## Verification

- Native macOS tests: 217 passed. Offline Docker ARM64 tests: 217 passed.
- One 2-minute job through the rebuilt preview app (`c2b47ef67952`, lite profile): completed, 4 lines, 2 overruns, first line at 75.2 s (previously 1.8 s).
- Dashboard: rendered off screen only; live hardware and runtime cards did not populate there, so the on-screen window is not verified.
- Known dashboard gaps: the 30 s row still shows the old hallucinated result as Completed, and the 15 min row shows the local-only render's figures.

## Second round (same day): better recognition, new default translator, voices

This section replaces the "Outputs" and "Remaining" sections above.

### ខ្មែរ (សង្ខេប)

- **សំឡេងប្រុសដើមខូច**៖ ម៉ូដែល VITS ប្រុសបញ្ចេញសំឡេងច្របូកច្របល់ (4/10)។ ឥឡូវប្រើសំឡេងស្រីដែលបន្ថយកម្រិតសម្រាប់តួប្រុស ហើយជ្រើសភេទតាមកម្រិតសំឡេងដើមរបស់តួ។
- **ការស្គាល់សំឡេងចិន**៖ Whisper large-v3-turbo ត្រឹមត្រូវ 16 ក្នុង 44 បន្ទាត់ដែលពិបាក (ម៉ូដែលចាស់ 5)។
- **អ្នកបកប្រែលំនាំដើម**៖ Hy-MT2 ជំនួស NLLB។
- **កំណែល្អបំផុត**៖ គ្មានការព្រមានស្វ័យប្រវត្តិ ប៉ុន្តែ **មិនទាន់មានជនជាតិខ្មែរស្តាប់ពិនិត្យ** ហើយនៅមានសំឡេងចិនដើមលេចចេញខ្លះ។
- **ម៉ូដែលក្នុងម៉ាស៊ីនតែឯង** នៅបកប្រែវែងពេក (ប្រហែល 19 បន្ទាត់លើសពេល)។

### What changed

| Finding | Fix |
|---|---|
| Male VITS export is distorted (4/10 by ear, against 9 to 10 for the others) | Men are voiced by the female VITS lowered 4 semitones (9/10 on film lines; MMS scored 6/10) |
| Voices were assigned by speaker number; the female narrator got a man's voice | Cast from the speaker's median pitch (`shadow/pitch.py`) |
| Translator assumed speech 1.5x faster than the voices deliver | Calibrated to 5.8 clusters a second; length judged against the dubbing slot |
| large-v3-turbo returned monologues of up to 35 s | Split at sentence ends and pauses |
| Manual correction duplicated when a line was split | Split lines are joined again |
| Dashboard counted an invented subtitle credit and hand-edited folders as evidence | Flagged; folders with `NOT_PIPELINE_EVIDENCE` are ignored |

Defaults: Hy-MT2 for every profile except `ultralite`; `INSTALL_LLM=1`. Existing `.env` files
need that line changed. The recogniser default is unchanged (`lite` uses whisper-small; `professional`
uses large-v3-turbo).

### 15-minute movie

| Version | Lines | Delayed | Overrun | Sped up |
|---|---|---|---|---|
| Local models only, turbo + Hy-MT2 + glossary, honest length check | 162 | 19 | 19 | 21 |
| AI-edited, final | 164 | 0 | 0 | 0 |

The local-only figures are worse than the first round's 5/8/10 because turbo transcribes speech that
whisper-small skipped, giving the translator far more text to fit.

Final file: `data/macos-preview/outputs/spring_15min_best_final_ai_edited/movie_khmer.mp4`.
Antigravity listened to 03:50-05:30 and 10:00-11:40 (7/10 and 8/10) and heard: original Mandarin
leaking near 05:03, 05:26 and 10:45; a few slurred words; some rushed exchanges. The rest of the film
has not been listened to.

### Remaining

1. Local translation is too wordy for short lines; this needs a better or fine-tuned model.
2. Spleeter leaves some original voice; a stronger separator is not installed.
3. Voice detection misses some shouting; two lines were added by hand in the final version.
4. Flat delivery, no per-character voices beyond pitch.
5. Native Khmer review, commercial corpus and voice rights, and full training are still blocked.
6. Not done: button-by-button UI audit, accessibility, Windows testing, 30 min and longer media.

### Translation speed in Docker

The generic ARM64 llama.cpp wheel had no dot-product kernels. The image now builds it from source on
ARM64 (ARMv8.2 or newer). Same 5-minute clip through the app: translation 813 s before, about 375 s
after. Docker is still far slower than native macOS, which uses the GPU. The `lite` profile uses 4
CPU threads; 8 threads translated a test sentence in 3.4 s against 5.8 s.

Docker ល្បឿនបកប្រែលឿនជាងមុនប្រហែលពីរដង ប៉ុន្តែនៅយឺតជាងដំណើរការផ្ទាល់លើ macOS ច្រើន។

## Third round: shorter local Khmer, quieter leaks, dashboard audit

### ខ្មែរ (សង្ខេប)

- ការបកប្រែក្នុងម៉ាស៊ីន៖ ឃ្លាយឺតក្នុងភាពយន្ត ១៥ នាទី ថយពី ១៩ មកនៅ ១។ ឃ្លាខ្លីខ្លះបាត់ន័យ ឬខុសន័យ ត្រូវការជនជាតិខ្មែរពិនិត្យ។
- សំឡេងចិនដើមដែលលេចចេញ៖ ថយច្រើន ប៉ុន្តែនៅសល់ព្យាង្គខ្លីមួយនៅនាទី 5:03។
- ផ្ទាំងគ្រប់គ្រង៖ បានចុចប៊ូតុងទាំងអស់ (មិនបានបង្កើតការងារពិត) និងកែបញ្ហាដែលរកឃើញ។

### Local translation (15 minutes, turbo + Hy-MT2 + glossary, no cloud AI)

| | Flagged | Overrun | Delayed | Sped up |
|---|---|---|---|---|
| Before | 19 | 19 | 19 | 21 |
| With the short-wording retry | 1 | 8 | 1 | 3 |

Lines that do not fit are retried with a "very short colloquial" prompt. This trades detail for
timing and some short versions are wrong, so these numbers measure fit, not meaning.

### Original-language leaks

A stronger separator (UVR-MDX-NET Voc_FT) was tried and not adopted: it left as many recognisable
Chinese characters in the background as Spleeter (8 against 5, out of 1,236) and was far slower.
Instead the background is lowered 8 dB while the original actors speak. On the 03:50-05:30
excerpt Antigravity now hears one clear syllable (05:03) and two faint traces, slight music
ducking, and rates intelligibility 8/10. Two hand-added shouts had been placed a second early.

### Dashboard audit

Every button on 14 screens was clicked in English and Khmer with an offscreen window; server
writes, processes and dialogs were stubbed, so this checks that controls respond without
errors, not that each operation succeeds. No application exceptions. Fixed: warning text left in
English on the Khmer screen, form fields without accessible names, cancelled jobs still saying
"Running". Not checked: the visible macOS window, keyboard-only use, screen readers.

Note: the disk is 98% full (about 10 GB free). Docker images and build cache use most of what can
be reclaimed; nothing was deleted.

Best video: `data/macos-preview/outputs/spring_15min_best_final3_ai_edited/movie_khmer.mp4`.
Local-only: `data/macos-preview/outputs/spring_15min_local_only_v2/movie_khmer.mp4`.

## Fourth round: status log and app runs with the current code

The dashboard has a **To Do** tab (under Logs & Results) listing each unfinished task, why, and
the next step; status changes go to `reports/status_history.log`; new movie jobs log one line per
quality problem. The 30-second test clip was recut from 236 s because the opening has no dialogue.

App runs in Docker, `lite` profile, local models only:

| Clip | Lines | Flagged | Overrun | Delayed | Sped up | Run time |
|---|---|---|---|---|---|---|
| 30 s | 11 | 0 | 2 | 0 | 0 | 229 s |
| 5 min | 42 | 1 | 4 | 1 | 1 | 783 s |
| 15 min | 174 | 4 | 14 | 10 | 14 | 2677 s |

The 15-minute run before these changes had 25 flagged, 23 overruns, 28 delayed and 35 sped up.
None of these clips is clean, and some translations are wrong in meaning (30 s line 2 renders
"spring" as "hot season"). Dataset, training and commercial rows remain blocked on licensed data.

ការសាកល្បងក្នុងកម្មវិធីប្រសើរជាងមុន ប៉ុន្តែមិនទាន់ស្អាតទាំងស្រុងទេ ហើយការបកប្រែខ្លះខុសន័យ។
