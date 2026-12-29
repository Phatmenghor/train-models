# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 20:30. On `main`, pushed.


## 2026-12-29 22:45: moved to tool-shadow
Projects live in `/Users/shadow/Freelance/tool-shadow/` (`shadow-translate`, `shadow-downloader`).
All translated videos were moved to `~/.Trash/shadow-translated-videos-2026-12-29` at the user's request.
Job `5a70a18d91ac` is cancelled (by request, mid re-voice for long lines); not restarted.

## 2026-12-29 22:30: folder renamed
Project is now `/Users/shadow/Freelance/tool-shadow/shadow-translate` (GitHub repo is still `train-models`).
A separate sibling, `../shadow-downloader`, is its own project; keep the two apart.
Latest everyday-speech clip `5a70a18d91ac`: 10 lines too long, 17 late (worse than the polished one).

## 2026-12-29 22:05: series folders
- Dark theme only. Queue grouped by folder; several folders at once; one output folder, asked for, mirrored per
  input folder with the video only (`deliver.py`; `.srt` is opt-in under Output).
- Series = folder name: voices, seeds and glossary reused; `.shadowref.json` export/import (`reference.py`).
- A worker keeps Whisper and VoxCPM loaded across one series and prepares the next episode meanwhile
  (16 GB machines). Unit-tested only: not yet run on two real episodes, and its time saving not measured.
- Translation asks for everyday friendly Khmer; re-voice job `5a70a18d91ac` run for comparison.

## 2026-12-29 22:40: new interface
- Three tabs (STUDIO, QUEUE, OUTPUTS), multi-video import and drag-and-drop, `queue_state.json`, charcoal/light
  design. 344 tests pass. Screens checked from screenshots at 1280x720; drag-and-drop and buttons not tried by hand.
- Voice: 24 steps + polish. `later_years_test_3m-9cada93e37dc/movie_khmer (2).mp4` is the polished one; the
  older `movie_khmer.mp4` stays until the owner has listened.

## Done (host 335 passed. Docker images not rebuilt. Nothing below is human-listened)
- One Gemini request (speaker, age/sex, emotion, joining, Khmer) with numbered frame sheets; Web Bridge is text only.
- Voice bank, voice memory, drawer swap/re-voice, per-line emotion/effect in Review.
- MLX Whisper large-v3-turbo downloaded (1.6 GB, `models/asr-whisper-large-v3-turbo-mlx`), now the default: clearly
  better Chinese than small on the 3 min clip.
- Translation waits 180 s per model; the last try of a short pass goes to a high-quota model.
- 3 min best Chinese and Khmer: job `9cada93e37dc`, `movie_khmer.mp4` (gemini-helium text, 3 duplicate
  speaker labels merged and ages set by hand): 69 lines, 5 long (max 0.73 s), 3 late (max 0.73 s).
  Older 3 min versions are in the Trash (`shadow-older-3min-2026-12-29`).
