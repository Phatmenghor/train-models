# Shadow AI Studio: full status report / របាយការណ៍ស្ថានភាពពេញលេញ

Date: 2026-12-27. Movie quality history is in
[TIMING_AND_QUALITY_2026-12-26.md](TIMING_AND_QUALITY_2026-12-26.md).

**The project is not complete.** The software runs end to end and its automated tests pass, but no
dub has been approved by a Khmer speaker, local translation is not accurate enough to publish
unedited, and training is blocked on licensed data.

**គម្រោងមិនទាន់ចប់ទេ។** កម្មវិធីដំណើរការបានពីដើមដល់ចប់ ហើយតេស្តស្វ័យប្រវត្តិជាប់ទាំងអស់ ប៉ុន្តែមិនទាន់មាន
អ្នកនិយាយភាសាខ្មែរអនុម័តសំឡេងបញ្ចូលណាមួយទេ ការបកប្រែក្នុងម៉ាស៊ីនមិនទាន់ត្រឹមត្រូវគ្រប់គ្រាន់
ហើយការបណ្តុះបណ្តាលត្រូវបានរាំងខ្ទប់ដោយសារគ្មានទិន្នន័យដែលមានអាជ្ញាបណ្ណ។

## 1. What works / អ្វីដែលដំណើរការ

| Area | Evidence | ភស្តុតាង |
|---|---|---|
| Automated tests | Pass natively on macOS and in offline Docker | តេស្តជាប់ទាំងលើ macOS និង Docker |
| Movie dubbing | 30 s, 2 min, 5 min and 15 min rendered through the app | បានបញ្ចូលសំឡេងភាពយន្តទាំង ៤ ប្រវែង |
| Pause, resume, cancel, retry | Run against the live app; all behaved | ផ្អាក បន្ត បោះបង់ និងសាកម្តងទៀត ដំណើរការ |
| Worker crash | Worker killed mid-translation; the job resumed and finished | បិទ worker ពាក់កណ្តាលការងារ ហើយការងារបន្តរហូតចប់ |
| Model verify and export | 3 models verified and packaged; archives open cleanly | ផ្ទៀងផ្ទាត់ និងនាំចេញម៉ូដែល ៣ បានជោគជ័យ |
| Offline inference | API health reports offline inference; tests run without network | ដំណើរការដោយគ្មានអ៊ីនធឺណិត |

## 2. Fixed in this work / បញ្ហាដែលបានកែ

| Problem / បញ្ហា | Fix / ដំណោះស្រាយ |
|---|---|
| Dub played up to 73 s early / សំឡេងចាក់មុនពេល | Word timestamps checked against voice detection |
| Invented subtitle and repeated lines / ឃ្លាប្រឌិត | Removed before dubbing |
| Quiet dialogue never transcribed / សន្ទនាស្រាលបាត់ | Second voice-detection pass over short windows |
| Distorted male voice / សំឡេងប្រុសខូច | Men use the female voice lowered in pitch |
| Long local translations / ការបកប្រែវែងពេក | Retry with a short colloquial prompt |
| Faint original voices in the background / សំឡេងដើមលេចចេញ | Background lowered while actors speak |
| Docker translation slow / Docker យឺត | llama.cpp built with ARM dot-product kernels |
| Pauses counted as crashes / ការផ្អាករាប់ជាការគាំង | Attempt count reset on resume and retry |
| Stale "Disk free" figure / ទំហំថាសចាស់ | Read on every request |
| No list of unfinished work / គ្មានបញ្ជីការងារនៅសល់ | To Do tab, status history, one log line per problem line |

## 3. Models / ម៉ូដែល

| Model | Use | Size | Licence | Commercial use |
|---|---|---|---|---|
| asr-whisper-small | Chinese recognition (`lite`) | 495 MB | MIT | yes |
| asr-whisper-large-v3-turbo | Chinese recognition (`professional`) | 1622 MB | MIT | yes |
| mt-hymt2-1.8b-gguf | Translation (default) | 1133 MB | Apache-2.0 | yes |
| mt-nllb-600m | Translation (`ultralite`) | 647 MB | CC-BY-NC-4.0 | **no** |
| mt-m2m100-418m-base | Training base | 1942 MB | MIT | yes |
| tts-khm-female-vits | Khmer voice (default) | 115 MB | CC-BY-SA-4.0 | yes, share-alike |
| tts-khm-male-vits | Khmer male voice (distorted) | 145 MB | CC-BY-SA-4.0 | yes, share-alike |
| tts-mms-khm | Khmer voice | 145 MB | CC-BY-NC-4.0 | **no** |
| spk-diarization | Speaker detection | 34 MB | MIT, Apache-2.0 | yes |
| sep-spleeter | Voice separation | 60 MB | MIT | yes |

Licences are as recorded in the model registry and have not had legal review.

## 4. Measurements / ការវាស់វែង

Hardware: MacBook Pro M1 Pro, 16 GB. Docker runs on CPU only.

### App runs, `lite` profile, local models

| Clip | Lines | Flagged | Overrun | Delayed | Sped up | Time |
|---|---|---|---|---|---|---|
| 30 s | 11 | 0 | 2 | 0 | 0 | 229 s |
| 5 min | 42 | 1 | 4 | 1 | 1 | 783 s |
| 15 min | 174 | 4 | 14 | 10 | 14 | 2677 s |

15 min before the fixes: 25 flagged, 23 overruns, 28 delayed, 35 sped up, 2360 s.

### Hardware profiles, 30 s clip

| Profile | Result | Lines | Overruns | Time | Peak memory per stage |
|---|---|---|---|---|---|
| ultralite | **fails**: `asr-whisper-base` is not downloaded | | | | |
| lite | completed | 11 | 2 | 205 s | 426 MB |
| standard | completed | 11 | 2 | 297 s | 426 MB |
| performance | completed | 11 | 1 | 361 s | 437 MB |
| professional | completed | 13 | 1 | 471 s | 438 MB |

The memory figure is what the job report records per stage, not the whole container's peak.

### Translation meaning

60 lines from the 15-minute film, three ways of prompting the local translator, scored blind by
Codex (not by a Khmer speaker): all three gave about 40 correct, 16 partly correct and 3 to 4
wrong. Prompting does not fix this; it needs a better or fine-tuned model.

ការកែ prompt មិនបានធ្វើឱ្យន័យប្រសើរឡើងទេ (ត្រឹមត្រូវប្រហែល ៤០ ក្នុង ៦០)។ ត្រូវការម៉ូដែលល្អជាងនេះ។

### Recognition and separation

- Recognition, 44 difficult lines: whisper-small 5 exact, large-v3-turbo 16 exact.
- Separation: UVR-MDX-NET Voc_FT was tried and not adopted; no better than Spleeter and far slower.
- Male voice intelligibility by ear (Antigravity): male VITS 4/10, MMS 6/10, female lowered 9/10.

## 5. Best video and listening review / វីដេអូល្អបំផុត

`data/macos-preview/outputs/spring_15min_best_v5_ai_edited/movie_khmer.mp4`

Film: *Spring in a Small Town* (1948, public domain). Text and the casting of each line were edited
by Codex, a cloud model. **No Khmer speaker has reviewed it.** It is not an output of the local
pipeline alone.

អត្ថបទ និងការចាត់តួអង្គត្រូវបានកែដោយ AI ពីចម្ងាយ ហើយ **មិនទាន់មានអ្នកនិយាយភាសាខ្មែរពិនិត្យទេ**។

### Listening results (Antigravity)

The whole film was heard on the version before the last one; scores per 100 seconds ran from
4/10 to 9/10. Its main finding, a male visitor voiced as a woman for the last two and a half
minutes, was fixed, and 12:30 to 15:00 was heard again: all three men sound male, 7/10. The rest
of the final file has not been re-heard; its text is unchanged.

| Still wrong | Where |
|---|---|
| Original Mandarin still audible | 2:56, 5:03, 5:25, 8:06, 8:28, 12:37, 13:04 |
| Garbled Khmer words, sometimes changing meaning (អូន heard as កូន) | throughout, worst 3:57, 8:00 to 9:30, 11:49 |
| One line possibly given to the wrong speaker | 9:29 |
| Rushed exchanges, flat delivery | 8:11, 14:05 |

សំឡេងចិនដើមនៅលេចចេញខ្លះ ពាក្យខ្មែរខ្លះស្តាប់មិនច្បាស់ ហើយសំឡេងរាបស្មើ។

## 6. Screenshots / រូបថតអេក្រង់

Rendered offscreen from the live app, so window chrome and Docker status differ from the macOS
window.

![Dashboard](screenshots/dashboard_en.png)
![To Do, English](screenshots/todo_en.png)
![To Do, Khmer](screenshots/todo_km.png)
![Models](screenshots/models.png)
![Movie page, Khmer](screenshots/movie_km.png)

## 7. Reviews by other agents / ការពិនិត្យដោយភ្នាក់ងារផ្សេង

- **Codex** reviewed the code in several rounds; the real bugs it reported were fixed, each with the
  tests passing afterwards.
- **Antigravity** listened to excerpts and, twice, to the whole film. Its findings drove the male
  voice, casting, missed-speech and background fixes.

Both are cloud services. They received the film's dialogue text, audio and project code.

## Testing the running application / ការសាកល្បងកម្មវិធីពិត

Done on 2026-12-27 in the macOS window, clicking the real controls.

| Step | Result |
|---|---|
| Start a 2-minute film from Movie Test | completed in 193 s, 4 lines, no automated warnings |
| Pause, resume, job logs during that run | worked; pause takes effect when the current stage ends |
| Run All Tests | 231 passed, shown in the live log |
| Language switch, Logs drawer | worked after the fixes below |

Result tabs, output list, model Verify and Export were clicked in an offscreen copy of the app,
because the background control tool could not select table rows.

Fixed from this testing: stale free-disk figure, typed values lost and windows left in the old
language after switching, clipped "Auto-scroll" label, output list preselecting a subtitle
instead of the video, passing test summary coloured as an error.

**Not clicked with real actions:** Import Modern Movie and Browse (system file dialog), dataset
import, evaluation, optimization and training buttons.

បានសាកល្បងលើកម្មវិធីពិត៖ បញ្ចូលសំឡេងភាពយន្ត ២ នាទី ផ្អាក បន្ត កំណត់ហេតុ និងដំណើរការតេស្ត។
បានកែបញ្ហា UI ដែលរកឃើញ។

## 8. Not done / អ្វីដែលមិនទាន់ធ្វើ

**Needs the owner / ត្រូវការម្ចាស់គម្រោង**

- Chinese-Khmer dialogue and Khmer voice recordings with training rights and consent.
- A modern or longer film that may be used.
- A Khmer speaker to listen and approve.
- A Windows computer for testing there.
- Permission for any full training run, and for downloading `asr-whisper-base`.

**Engineering still open / ការងារបច្ចេកទេសនៅសល់**

- Local translation meaning and length.
- Speaker detection merges different characters, so the local pipeline can give a man a woman's
  voice. Speakers can be corrected by hand in Review.
- One expressive voice per gender; delivery is flat.
- No button-by-button test with real actions; no accessibility test with a screen reader.
- Model research covered recognition and separation only, not new Khmer voices or translators.
- Films of 30 minutes, 60 minutes and full length are untested.
