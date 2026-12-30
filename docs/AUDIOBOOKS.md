# Audiobook operating guide

For the complete project entry point, start with the [main README](../README.md).
For only the commands, use the [audiobook command card](../AUDIOBOOK_COMMANDS.md).
This guide covers the private tools present on this Mac, checked against the
local launcher and renderer. They are not a built-in Voicebox tab or part of a
fresh clone: `voice-profile/` is ignored and `voice-profile/build/` has its own Git
history. Its existing repository has no configured remote.

## Start here

```bash
cd /Users/manexlizaso/Developer/manex/voicebox
python3 voice-profile/build/make_audio.py
```

The launcher needs a Python interpreter with Tk. Its constants currently point
render workers to `voice-profile/.venv/bin/python`, Voicebox to
`backend/venv/bin/python`, and FFmpeg/FFprobe to `/opt/homebrew/bin/`.
Installing the main backend alone does not create the private renderer environment
or supply the narrator samples. If moving the workspace, inspect these paths in
`voice-profile/build/make_audio.py` before launching.

The launcher defaults to `http://127.0.0.1:17494`, but automatically reuses a
compatible local backend serving the same data directory, including port `17493`
or a custom port. The terminal prints the selected URL. It starts a backend when
needed and retries if a competing owner exits during startup. The data directory
defaults to `/Users/manexlizaso/Developer/manex/voicebox/data`; an explicit
`VOICEBOX_URL` disables switching to another address.

| Launcher setting | Default / meaning |
| --- | --- |
| `VOICEBOX_ROOT` | Main checkout path above |
| `VOICEBOX_URL` | `http://127.0.0.1:17494` |
| `VOICEBOX_DATA_DIR` | `<VOICEBOX_ROOT>/data`; passed to backend `--data-dir` |
| `VOICEBOX_BACKEND_LOG` | `/tmp/voicebox-backend.log` |

The shell renderer `voice-profile/build/voice.sh` also accepts `AUDIOBOOK_PYTHON`.
That shell setting is not an override for the GUI's separate Python constant.
Do not run competing generations through the desktop and book backends on the
same Apple GPU. Keep the backend stable, without development reloads, for a book.

## New book

1. Choose **New audiobook** and the narrator variants to evaluate.
2. Choose source and chapters. EPUB, repaired JSON, Markdown, and plain text are
   supported. When an EPUB has a repaired sibling manifest, inspect the selected
   narration text and chapter list before accepting it.
3. Select an output directory and `.m4b`, `.m4a`, `.mp3`, or `.wav`. Review title,
   author, and narrator metadata; these also determine the final filename.
4. Review disk capacity. The wizard checks backend storage and output volumes,
   selected voices, partial audio, assembly intermediates, and headroom.
5. Prefer **Demo rendering (5 min/voice)** when comparing narrators. Each voice
   receives the same representative excerpt and produces a lossless WAV. Five
   minutes is a planning estimate, not a duration guarantee.
6. Listen, select a narrator, and start full rendering. While the setup window
   remains open, the chosen demo voice can be carried back into book setup. After
   reopening an old demo, listen to its outputs and create a new book with the winner.

Voice definitions are in `voice-profile/build/voices/`; original reference audio
and transcripts are in `voice-profile/samples/`. Backend profile IDs are runtime
handles. The renderer's frozen voice content identifies reusable audio.

## Review Spanish narration

New phrased jobs use the updated Spanish planner. It keeps titles such as
`Dra.` together with the name and separates short questions such as
“¿Y si ese cuerpo frágil es sólo la semilla del mal? ¿Podrías detenerlo?”.
Saved v4 jobs retain their old phrases and seed positions. Start a new demo
to compare the changes. The review controls apply only to **phrased** voices.

In **Ready to render**, choose how to review each phrase.

| Option | What happens |
| --- | --- |
| **Off** (default) | Render once with the voice's configured pauses. |
| **Local (Whisper)** | Transcribe locally, check the spoken words and compare delivery with the narrator's recordings. |
| **Astra** | Send generated speech to OpenAI for a blind transcription, then send the take, transcript and script for a timestamped assessment. Original recordings stay local. |

The wizard asks for permission before each paid Astra session, including
when you resume a job. You can paste an [OpenAI API key](https://platform.openai.com/api-keys)
in the masked prompt or use the key from the shell that launched the wizard.

To reuse a key on this Mac, put a single `OPENAI_API_KEY=...` line in
`.env.local` at the root of the Voicebox checkout. Replace the dots with
your key in a text editor. This file stores the key in **plain text**.
Git ignores it. Keep it out of shared copies and restrict access to your
account with `chmod 600 .env.local` from that directory. The wizard skips the
paste prompt when the file is valid and the shell has no key. Removing the
line stops reuse on the next launch. Keys stay out of saved jobs, command
arguments and reports.

API usage can incur charges. Start with a short excerpt. Each spoken take uses two requests,
so three takes can cost six requests per phrase per voice. An interrupted
phrase can be reviewed again on resume. Completed reviews are reused.

When local Whisper is installed, it also checks words on takes that Astra
passes. A substitution, missing word or added word can trigger a retake.
An accent-only disagreement from this second listener does not trigger extra
requests. The review report keeps both transcripts for flagged takes.

Both review modes can try up to two more readings of the same words.
After two word-level failures, the last attempt may read shorter groups
and join them for a fresh check of the complete phrase.
Only passing takes can replace the first. Pitch variation, relative emphasis
and pauses help choose between them. The general pacing adjustment changes
a gap by at most 15% or 60 ms, whichever is smaller. If no take passes, the first remains flagged
for listening. Unrecoverable silence and reviewer failures stop the job.
Estimates exclude review time and retries.

For command-line rendering, add `--review local` or `--review astra` to
`voice-profile/build/voice.sh render`. Each installed narrator supplies its
own style sample. Override it with
`--review-reference narrator.wav`. For exact readings, supply
`--review-originals originals.json` with entries such as
`{"¿Y si todo se repite?": "originals/repite.wav"}`. Paths are relative
to the JSON file. Only exact text matches use the original pitch, emphasis,
timing and pause contours. Other phrases use general narrator measurements.

For new jobs with an originals map and no explicit phrase algorithm, the
renderer uses `phrased-v9` when it matches at least one more recording and
keeps all the `phrased-v6` matches in place. Otherwise it keeps the v6 cuts.
Saved jobs keep their original algorithm. To force either version, pass
`--phrase-algorithm phrased-v9` or `--phrase-algorithm phrased-v6`.

With `phrased-v9`, an exact recording can also guide pauses within a single
phrase. When the breaks line up, the renderer adds or removes up to 250 ms
of digital silence per break. If the recording has more pauses than the
take, the renderer can still adjust a break by up to 200 ms when it has
only one plausible match in either direction. It never adds a break in
the middle of speech. Check `matched_pause` in the take's review and listen
to the result.

For a recording that contains two adjacent Spanish sentences, use the
complete pair as a key, for example
`{"¿Qué ocurrió? Nadie contestó.": "originals/respuesta.wav"}`.
Pass `--phrase-algorithm phrased-v9` explicitly with `--review-originals`
to use this option. The renderer estimates the boundary from the words
and voiced duration. When it finds one clear pause there, it adjusts
the gap by up to 250 ms to follow that recording. Ambiguous boundaries
keep the usual pacing. A paired key affects the gap only. Supply individual
keys as well to compare the delivery of each sentence.
Use a fresh output folder when changing reviewer, model or references.

The local reviewer expects MLX Whisper, SciPy and Praat in the private
environment. Set `VOICEBOX_WHISPER_DIR` to an existing MLX checkpoint or
install the pinned model once from the project root.

```bash
voice-profile/.venv/bin/hf download mlx-community/whisper-small-mlx config.json weights.npz --revision 45f3915923c7a79a5a5b5a7d909d39aeb0e5630e --local-dir voice-profile/finetuning/whisper-small-mlx-45f3915
```

The wizard saves a private `.review.json` beside each reviewed output.
The standalone renderer writes `review.json` in its output directory.
These reports include excerpt text, transcripts, chapter-relative times,
scores and requested seeds for flagged or retried phrases. Check them by
ear before using the [fine-tuning listening plan](../scripts/finetune_qwen/README.md#listening-priorities).

## Narrator selection and recovery

**Which voices?** lists the local reference-audio presets and installed fine-tuned
narrators from Voicebox. Select either kind for a demo or a complete audiobook.
Both use the same saved-progress workflow.

On Macs with the Fabián voices installed, open
`voice-profile/finetuning/modes/index.html` to compare the same Spanish
passages in **Regular**, **Cinema** and **Podcast**. Regular keeps the
model previously called Regular V2.

The three profiles share that model. A short phrase can sound identical
in all three. Listen to a paragraph to compare pauses. With review off,
the wizard can reuse a phrase across voices within one job when the model,
spoken text, seed and synthesis settings match. Reviewed takes stay separate
so each voice can use its own reference.

Choose **Local (Whisper)** or **Astra** to enable retakes. The wizard
starts with review off. Each new mode supplies its own local listening
reference when review is enabled. An explicit `--review-reference`
overrides that choice. Try a short demo first.

The wizard selects **Regular** by default when Voicebox can verify its
checkpoint. Its internal identifier remains `finetuned:fabian-regular-v2`.
Select a different narrator in the wizard to use it for a new recording.
For installed fine-tuned voices, the wizard takes pause spacing from a local
descriptor only when its model identity matches the verified Voicebox profile.
Resumed jobs keep their original settings.

Fine-tuned jobs freeze the checkpoint manifest hash, speaker, rendering settings,
and runtime revision. Long text is split deterministically into model-sized units;
finished phrases are checksum-verified and reused on resume. Keep the installed
checkpoint and its `data/finetuned_voices/` registration: the job stores their
identity, not a second copy of the model weights. Missing profile metadata can be
recreated automatically. Missing or changed model files stop the render with an
explanation, preserving existing audio instead of mixing different models.

If a fine-tuned model reaches its duration limit, generation retries the affected
unit with two fixed alternative seeds. Longer units can then use bounded smaller
chunks. Successful first attempts keep their original audio. Exhausted recovery
returns a specific synthesis error instead of repeating an HTTP 500 as though
the backend were offline; incomplete model output is never saved as completed.

## Saved progress and files

| Item | Location / lifetime |
| --- | --- |
| Central saved jobs | `~/Library/Application Support/Fabian Audiobook Maker/progress/` |
| Job contents | Mutable `job.json` plus frozen normalized text, references, voice definitions, and controlling settings |
| Partial audio / phrase pool | Hidden directories in the selected output folder, with their paths recorded in the saved job |
| Backend artifacts | The backend's actual `generations/`, with profile copies in `profiles/` and metadata in `voicebox.db` |
| Final audiobook | Selected output directory, with title/variant/identity in its filename |
| Durable book log | Selected output directory, with `[progress <job-id>]` in its name |
| Backend startup diagnostics | `/tmp/voicebox-backend.log`, unless overridden |

Find the backend's actual storage rather than inferring it from a port (substitute
the URL printed by the launcher if different):

```bash
curl --fail --silent --show-error http://127.0.0.1:17494/health/filesystem \
  | python3 -m json.tool
```

For example, the existing Soi Cowboy audiobook is in
`/Users/manexlizaso/Developer/manex/ebook/ebook/la-balada-de-soi-cowboy/`.
This is an output choice, not a hardcoded location for all books.

## Pause, resume, and recovery

- **Save progress** writes the durable checkpoint. Automatic saves also run on a
  five-minute timer and after meaningful phases; render manifests retain completed units.
- **Save & close** stops the active renderer with progress retained. A hard
  interruption may require repeating the unit that was in flight.
- Reopen the wizard and choose **Resume**. If the renderer is still alive, the
  launcher can attach to its progress instead of creating a competing writer.
- Resume validates frozen input identity and completed WAV checksums. It does
  not adopt a file merely because its name looks like a completed phrase.
- A changed model/runtime fingerprint blocks exact resume. Restore the matching
  implementation or start a new job; never rewrite saved hashes to bypass the check.
- The reviewed `dur-v1` recovery update has one specific migration for saved
  fine-tuned phrase jobs. After reopening the launcher, **Resume** verifies the
  original inputs and every completed WAV, preserves the original manifest and
  records the source runtime for reused audio. Other runtime/model changes remain
  blocked. If the old backend is still running, restart it before resuming.
- Failed mastering or a partial multi-voice result keeps progress. Successful
  cleanup happens only after every selected final output passes validation.
- **Remove** removes the saved job and its owned reusable pool metadata/cache;
  it keeps partial render WAVs and final books. It is not a disk-space cleanup
  operation for every artifact belonging to a book.

Back up both the central progress store and output work directories while stopped.
Keep the corresponding private voice assets and runtime revision. A final M4B is
a listening copy, not a synthesis checkpoint.

## Quality and time

The current audiobook contract uses Spanish Qwen `1.7B` with the pinned MLX
implementation; the base chunked contract is 1,200 characters, 10 ms crossfade,
and a fixed seed. Individual narrator definitions and phrased jobs freeze their
own additional parameters. Preserve those saved settings when resuming.

The pipeline includes the selected delivery processing and mastering. Do not
apply an old manual pitch or loudness recipe a second time to a wizard output.
M4B/M4A/MP3/WAV share the mastering contract, but their codecs are not all lossless.
Choose the format deliberately and compare listening quality on the demo.

Verified phrase reuse avoids repeating identical synthesis across compatible
variants. The two recent renderer I/O improvements use direct SoundFile reads for
compatible mono 24 kHz PCM16 WAVs and compact one-pass JSON checkpoints. FFmpeg
fallback and checkpoint flush frequency are retained. Byte-preservation tests
passed; these changes do not alter model sampling or mastering.

Autoregressive TTS still synthesizes new phrases sequentially. A long book also
needs final assembly and mastering. Keep a single inference worker, avoid reloads,
and compare narrators on demos. Switching to a smaller/quantized model, changing
reference length, chunking, or processing requires a separate quality comparison.
No full 13-hour generation-time benchmark was performed in the latest audit.

## Implementation map

| File in `voice-profile/build/` | Role |
| --- | --- |
| `make_audio.py` | GUI, backend startup, voice/source/output selection, resume and attachment |
| `audiobook_progress.py` | Durable jobs, frozen input bundles, locks, progress validation |
| `audiobook_sources.py` | Book ingestion and normalized chapters |
| `audiobook_capacity.py` | Storage estimates and capacity checks |
| `render_book.py` | Chunked book rendering |
| `render_phrased.py` | Phrase rendering, verified reuse, and manifests |
| `voice.sh` | Command-line entry point for narrator operations |
| `import_profile.py` | Idempotent import/update of the private narrator profile |

Historical investigations and measured benchmarks are in [RUN_NOTES.md](../RUN_NOTES.md)
and the local `voice-profile/analysis/` directory. Those records describe their
specific revisions; use this guide and the README for current operation.
