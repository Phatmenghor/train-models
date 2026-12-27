# Shadow AI Studio: full status report / របាយការណ៍ស្ថានភាពពេញលេញ

Date: 2026-12-27. Movie quality history is in
[TIMING_AND_QUALITY_2026-12-26.md](TIMING_AND_QUALITY_2026-12-26.md).

**The project is not complete.** The software runs end to end and its automated tests pass, but no
dub has been approved by a Khmer speaker, local translation is not accurate enough to publish
unedited, and training is blocked on licensed data.

**គម្រោងមិនទាន់ចប់ទេ។** កម្មវិធីដំណើរការបានពីដើមដល់ចប់ ហើយតេស្តស្វ័យប្រវត្តិទាំងអស់បានឆ្លងកាត់។ ប៉ុន្តែមិនទាន់មានអ្នកនិយាយភាសាខ្មែរណាម្នាក់អនុម័តវីដេអូដែលបានបញ្ចូលសំឡេងជាភាសាខ្មែរនៅឡើយទេ។ ការបកប្រែនៅលើម៉ាស៊ីនមិនទាន់ត្រឹមត្រូវគ្រប់គ្រាន់សម្រាប់ចេញផ្សាយដោយមិនកែសម្រួល ហើយការបណ្តុះបណ្តាលមិនទាន់អាចចាប់ផ្តើមបាន ដោយសារខ្វះទិន្នន័យដែលមានអាជ្ញាបណ្ណសម្រាប់ប្រើក្នុងការបណ្តុះបណ្តាល។

## 0. Corrected movies, later on 2026-12-27 / វីដេអូដែលបានកែតម្រូវ

Folder: `data/macos-preview/outputs/best_2026-12-27/<length>/movie_khmer.mp4`. Earlier renders are kept.

Rendered natively on the M1 Pro GPU with the `professional` profile (large-v3-turbo recognition, voice
separation, female VITS lowered for men), then every line checked by Codex and flagged lines shortened.

| Clip | Before: overrun / delayed / sped up / flagged | After | Lines rewritten by AI | Antigravity by ear (after) |
|---|---|---|---|---|
| 30 s | 2 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 12 of 13 | 5/10 |
| 2 min | not recorded | 0 / 0 / 0 / 0 | 4 of 5 | 7.5/10 |
| 5 min | 4 / 1 / 1 / 1 | 0 / 0 / 0 / 0 | 45 of 48 | 5/10 |
| 15 min | 14 / 10 / 14 / 4 | 0 / 0 / 0 / 0 | 140 of 166 | SCORE900 |

The "before" figures are the earlier `lite` runs in section 4 (the old 30 s video that was listened to
was `ultralite`). The scores were given before the last corrections to the 30 s and 5 min files, and
different listening runs are not strictly comparable.

**Read this before using them:** most of the Khmer is now AI text that no Khmer speaker has checked.
The local pipeline alone does not reach this. The dialogue was sent to a cloud service.

**Still wrong (heard by Antigravity):** flat single voice for all men; some words pronounced badly by
the Khmer voice model (និទាឃរដូវ, បន្តិចម្ដងៗ, ទ្វារ, បន្ទប់); Mandarin reported audible at a few
places in the 5 min film. A test with speech recognition found almost none in the separated background,
so the mix was not changed. Listen there yourself.

ខ្មែរ៖ ការព្រមានស្វ័យប្រវត្តិទាំងអស់ក្នុងវីដេអូថ្មីទាំងបួនគឺសូន្យ ប៉ុន្តែអត្ថបទខ្មែរភាគច្រើនត្រូវបាន AI
សរសេរឡើងវិញ ហើយ **មិនទាន់មានអ្នកនិយាយភាសាខ្មែរពិនិត្យទេ**។ សំឡេងនៅតែរាបស្មើ ពាក្យខ្លះបញ្ចេញសំឡេងមិនច្បាស់
ហើយកន្លែងខ្លះអាចនៅឮសំឡេងចិន។

Also fixed: `lite` now separates voices when the model is installed; ten desktop UI defects; review
findings from Codex. Tests: 247 passed on macOS; 240 passed and 7 skipped in Docker (its image has no
video module).

## 1. What works / អ្វីដែលដំណើរការ

| Area | Evidence | ភស្តុតាង |
|---|---|---|
| Automated tests | Pass natively on macOS and in offline Docker | តេស្តបានឆ្លងកាត់ទាំងពេលដំណើរការផ្ទាល់លើ macOS និងពេលដំណើរការក្នុង Docker ដោយគ្មានការតភ្ជាប់បណ្តាញ |
| Movie dubbing | 30 s, 2 min, 5 min and 15 min rendered through the app | កម្មវិធីបានបង្កើតវីដេអូបញ្ចូលសំឡេងប្រវែង ៣០ វិនាទី ២ នាទី ៥ នាទី និង ១៥ នាទី |
| Pause, resume, cancel, retry | Run against the live app; all behaved | មុខងារផ្អាក បន្ត បោះបង់ និងព្យាយាមម្តងទៀត សុទ្ធតែដំណើរការក្នុងការសាកល្បងលើកម្មវិធីកំពុងដំណើរការ |
| Worker crash | Worker killed mid-translation; the job resumed and finished | បានបង្ខំឱ្យដំណើរការរបស់ worker បញ្ឈប់នៅពេលកំពុងបកប្រែ ហើយការងារនោះបានបន្តរហូតដល់ចប់ |
| Model verify and export | 3 models verified and packaged; archives open cleanly | បានផ្ទៀងផ្ទាត់ និងវេចខ្ចប់ម៉ូដែលចំនួន ៣ ហើយអាចបើកឯកសារបណ្ណសារទាំងនោះបានដោយគ្មានបញ្ហា |
| Offline inference | API health reports offline inference; tests run without network | របាយការណ៍ស្ថានភាព API បង្ហាញថាម៉ូដែលដំណើរការក្រៅបណ្តាញ ហើយតេស្តបានដំណើរការដោយគ្មានការតភ្ជាប់បណ្តាញ |

## 2. Fixed in this work / បញ្ហាដែលបានកែ

| Problem / បញ្ហា | Fix / ដំណោះស្រាយ |
|---|---|
| Dub played up to 73 s early / សំឡេងដែលបានបញ្ចូលចាក់មុនពេលកំណត់រហូតដល់ ៧៣ វិនាទី | Word timestamps checked against voice detection |
| Invented subtitle and repeated lines / ចំណងជើងរងដែលប្រព័ន្ធបង្កើតឡើងដោយគ្មានប្រភព និងឃ្លាដែលស្ទួន | Removed before dubbing |
| Quiet dialogue never transcribed / ការសន្ទនាដែលមានសំឡេងតិចមិនត្រូវបានចម្លងជាអត្ថបទ | Second voice-detection pass over short windows |
| Distorted male voice / សំឡេងបុរសបែក | Men use the female voice lowered in pitch |
| Long local translations / អត្ថបទដែលបកប្រែនៅលើម៉ាស៊ីនវែងពេក | Retry with a short colloquial prompt |
| Faint original voices in the background (reduced, still audible in places) / នៅតែឮសំឡេងនិយាយដើមតិចៗពីផ្ទៃខាងក្រោយ | Background lowered while actors speak |
| Docker translation slow / ការបកប្រែក្នុង Docker ដំណើរការយឺត | llama.cpp built with ARM dot-product kernels |
| Pauses counted as crashes / ប្រព័ន្ធរាប់ការផ្អាកថាជាការគាំង | Attempt count reset on resume and retry |
| Stale "Disk free" figure / តួលេខទំហំទំនេរលើថាសមិនបានធ្វើបច្ចុប្បន្នភាព | Read on every request |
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

Licences, including the commercial-use column, are as recorded in the model registry and have not
had legal review.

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
wrong. The three tested prompts scored about the same; a better or fine-tuned model is the next
thing to test.

Codex បានវាយតម្លៃការបកប្រែឃ្លាចំនួន ៦០ ពីវីដេអូប្រវែង ១៥ នាទី ដោយមិនដឹងថាការបកប្រែនីមួយៗប្រើសេចក្តីណែនាំបែបណា។ ការវាយតម្លៃនេះមិនបានធ្វើឡើងដោយអ្នកនិយាយភាសាខ្មែរទេ។ ក្នុងចំណោមវិធីផ្តល់សេចក្តីណែនាំទាំងបី វិធីនីមួយៗបកប្រែបានត្រឹមត្រូវប្រហែល ៤០ ឃ្លា ត្រឹមត្រូវមួយផ្នែកប្រហែល ១៦ ឃ្លា និងខុសពី ៣ ទៅ ៤ ឃ្លា។ វិធីទាំងបីផ្តល់លទ្ធផលប្រហាក់ប្រហែលគ្នា។ ជម្រើសសម្រាប់សាកល្បងបន្តគឺប្រើម៉ូដែលដែលមានគុណភាពខ្ពស់ជាងនេះ ឬបណ្តុះបណ្តាលម៉ូដែលបន្ថែម។

### Recognition and separation

- Recognition, 44 difficult lines: whisper-small 5 exact, large-v3-turbo 16 exact.
- Separation: UVR-MDX-NET Voc_FT was tried and not adopted; no better than Spleeter and far slower.
- Male voice intelligibility by ear (Antigravity): male VITS 4/10, MMS 6/10, female lowered 9/10.

## 5. Latest edited video and listening review / វីដេអូដែលបានកែសម្រួលចុងក្រោយ និងលទ្ធផលពិនិត្យដោយការស្តាប់

`data/macos-preview/outputs/spring_15min_best_v5_ai_edited/movie_khmer.mp4`

Film: *Spring in a Small Town* (1948, public domain). Text and the casting of each line were edited
by Codex, a cloud model. **No Khmer speaker has reviewed it.** It is not an output of the local
pipeline alone.

Codex ដែលជាម៉ូដែលដំណើរការលើសេវាពពក បានកែសម្រួលអត្ថបទ និងការកំណត់ថាតួអង្គណានិយាយឃ្លានីមួយៗ។ មិនទាន់មានអ្នកនិយាយភាសាខ្មែរណាម្នាក់ពិនិត្យវីដេអូនេះនៅឡើយទេ។ វីដេអូនេះបានឆ្លងកាត់ទាំងដំណើរការលើម៉ាស៊ីន និងការកែសម្រួលដោយ Codex។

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

នៅតែឮសំឡេងនិយាយភាសាចិនកុកងឺដើមនៅកន្លែងខ្លះ។ ពាក្យខ្មែរខ្លះស្តាប់ទៅខុសរហូតដល់ប្តូរអត្ថន័យ ដូចជា «អូន» ដែលស្តាប់ទៅដូចជា «កូន»។ នៅនាទី ៩:២៩ ឃ្លាមួយអាចត្រូវបានកំណត់ឱ្យតួអង្គខុស។ ការសន្ទនាខ្លះលឿនពេក ហើយសំឡេងនិយាយខ្វះការឡើងចុះតាមអារម្មណ៍។

### 30-second clip, listened to by Antigravity on 2026-12-27

This clip was rendered with the weakest setting (`ultralite`: whisper-base recognition, NLLB
translation, no voice separation). The automated checks showed no warnings, but
Antigravity still reported, by ear (AI opinion, not checked by a Khmer speaker):

| Finding | Where |
|---|---|
| Wrong words ("winter" for spring, "muscles" for health, "crisis" from a misheard 围巾) | 0:00 to 0:13 |
| Parts of lines dropped | 0:00 to 0:20 |
| Faint original Mandarin | 0:11, 0:19, 0:26 |
| Rushed or stuttering delivery | 0:21 to 0:27 |
| Female voice for a man | 0:27 to 0:29 |

So a clean warning count does not mean the dub is correct.

ទោះបីការត្រួតពិនិត្យស្វ័យប្រវត្តិមិនបង្ហាញការព្រមានក៏ដោយ AI (Antigravity) នៅតែរកឃើញពាក្យខុសន័យ
ឃ្លាបាត់ សំឡេងចិនដើម និងសំឡេងស្រីសម្រាប់តួប្រុស ក្នុងវីដេអូ ៣០ វិនាទី។ មិនទាន់មានអ្នកនិយាយភាសាខ្មែរពិនិត្យទេ។

## 6. Screenshots / រូបថតអេក្រង់

Rendered offscreen from the live app, so window chrome and Docker status differ from the macOS
window.

![Dashboard](screenshots/dashboard_en.png)
![To Do, English](screenshots/todo_en.png)
![To Do, Khmer](screenshots/todo_km.png)
![Models](screenshots/models.png)
![Movie page, Khmer](screenshots/movie_km.png)

## 7. Reviews by other agents / ការពិនិត្យដោយភ្នាក់ងារ AI ផ្សេងទៀត

- **Codex** reviewed the code in several rounds; the real bugs it reported were fixed, each with the
  tests passing afterwards.
- **Antigravity** listened to excerpts, to the whole film and again to its last part. Its findings drove the male
  voice, casting, missed-speech and background fixes.

Both are cloud services. They received the film's dialogue text, audio and project code.

## Testing the running application / ការសាកល្បងលើកម្មវិធីដែលកំពុងដំណើរការ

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

ក្នុងបង្អួចកម្មវិធីលើ macOS ការបញ្ចូលសំឡេងវីដេអូប្រវែង ២ នាទីបានបញ្ចប់ក្នុងរយៈពេល ១៩៣ វិនាទី ដោយមាន ៤ ឃ្លា ហើយប្រព័ន្ធមិនបានបង្ហាញការព្រមានដោយស្វ័យប្រវត្តិទេ។ មុខងារផ្អាក បន្ត និងមើលកំណត់ហេតុការងារដំណើរការបាន។ ការផ្អាកមានប្រសិទ្ធភាពនៅពេលដំណាក់កាលកំពុងដំណើរការបានបញ្ចប់។ តេស្តចំនួន ២៣១ បានឆ្លងកាត់ ហើយមុខងារប្តូរភាសា និងផ្ទាំងកំណត់ហេតុដំណើរការបានបន្ទាប់ពីការកែបញ្ហា។

## 8. Not done / អ្វីដែលមិនទាន់ធ្វើ

**Needs the owner / អ្វីដែលត្រូវការពីម្ចាស់គម្រោង**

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
