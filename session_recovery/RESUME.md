# Resume Voicebox development · save 6

The owner asked to stop development here and leave the studio usable. This is a portable development handoff dated 30 December 2026. It supersedes the earlier session notes. It has no timer or restart action. The longer voice comparison remains unfinished.

## First five minutes

1. Read [the listening and launch guide](README.md) and [the saved measurements](state.json). Work from the Voicebox root. Paths in these notes are relative to that root. No external assistant memory is needed.
2. Inspect the current Git status in each checkout. They are independent repositories. The `git` entries in `state.json` describe the working copies **before the handoff commits**. Newer heads and clean working trees are expected. Use the file checks below to verify the installation. Preserve newer work, including untracked files. The earlier profile retirements were deliberate. Do not restore them, delete history or apply patches automatically.
3. Run the read-only checks below. The first command reads about 5 GB in place. It checks files and the registration paths. It never contacts the backend, starts training or opens a credential file. A difference can reflect an intentional edit or a move. Investigate it before using dependent results.
4. Follow the [audiobook guide](../docs/AUDIOBOOKS.md). In the wizard, confirm **Regular**, **Cinema** and **Podcast** are available. A user's subsequent selection should be preserved. Listen to the three [short samples](README.md#listen-now) before comparing a new candidate.

```sh
python3 session_recovery/verify.py
git status --short --branch
git -C voice-profile status --short --branch
git -C voice-profile/build status --short --branch
voice-profile/build/voice.sh list
```

## What is live

The last verified environment was an Apple Silicon Mac using the local Python environments. The wizard uses Python 3.13 with Tk, the renderer uses `voice-profile/.venv`, and the backend uses `backend/venv` with Python 3.12. FFmpeg and FFprobe are installed under `/opt/homebrew/bin`. The wizard found the existing backend on loopback port 17494. Let it discover the backend again. Database and registration files are under `data/`. The local legacy catalog is intentionally empty.

The three choices share the merged weights in `voice-profile/finetuning/fabian-regular-v2/model/`. [Voice settings](../voice-profile/build/voices/README.md) select natural pitch, different review recordings, pauses and `phrased-v9`. Regular V2 is named Regular. The former fallback was removed. Keep these three choices and prefer the installed voice whenever results are mixed.

The published [listening report](../voice-profile/finetuning/modes/diccion/RESULTADOS.md) describes the earlier release. In subsequent 36-passage trials no candidate won consistently. On 48 follow-up passages the 320-step Podcast model won 25 comparisons and the 320-step Regular model won 23. These small margins did not justify a switch. Those trials used a different training plan from the unfinished comparison below.

At handoff the wizard reached source selection, all three voices rendered the same two chapters with local review, and each saved job resumed. A damaged temporary chapter was rebuilt byte-for-byte without new synthesis. Each M4B was decoded and checked for chapter order, timing, peak and loudness. The live database was left alone. This short test covers playback and recovery. Long books and word accuracy still require listening checks.

## First unfinished comparison

Use `session_recovery/private/run-6.zip` on the trusted machine. It contains private speech excerpts and unreleased work. Verify it first. Inspect its index and unpack only needed entries into a fresh private work directory outside the checkout. Keep the archive unchanged. Internal paths start at the archive root. `project/` represents the current Voicebox root and `library/` represents the owner's audiobook library. Historical paths in the original training contract and draft context are evidence only.

- **Start with Podcast.** Read `podcast/comparison.json`, `done.json` and `pending.json` in that folder. The 36 passages have fixed seeds, spoken text and gaps. There are 36 installed controls and four candidate takes, all with prior Astra results. Only 104 candidate takes remain. First verify a previously generated candidate by matching its decoded PCM, seed and model identity. Keep results from a changed runtime separate.
- **Keep the model fixed.** All 480 training steps finished. In `podcast/adapters/` the four small snapshots have sidecars and a shared contract. Use steps 120, 240 and 480 for the comparison. Step 240 had the lowest development loss. Step 360 remains diagnostic. The older optimizer slots are obsolete. Never register a candidate just to listen to it.
- **Reproduce locally.** [mode_train.py](../voice-profile/finetuning/modes/training/mode_train.py) supplies `training_parent(PARENT)`, `check_parent`, `read_candidate`, `verified_merge` and `mlx_candidate`. Use the restored parent to apply one adapter at a time. Applying it directly to the installed merged weights would count earlier training twice. The live adapter is `voice-profile/finetuning/fabian-regular-v2/training/step-000480.safetensors`. All five sets of projections were verified from the project at handoff.
- **Follow the recorded method.** The archive's `methods/say.py.txt` describes the exact audio path. Use the checkout's `synthesize_sample`, the recorded seed plus the zero-based phrase index, normalization, 24 kHz mono PCM16, edge trimming and stored gaps in samples. Treat the archived research code as reference material. Rebuild a local driver against the current project. Write new results separately. Preserve the frozen code hashes in the comparison.
- **Evaluate.** Compare first takes separately from reviewed takes. Check words with local Whisper and the local Cohere recognizer if available. Use blind, order-balanced judgments of clarity, voice identity, timing and naturalness. For paid reviews use only generated speech and its target text under current authorization. Never send reference audio. Require independent confirmation before replacing any voice. Recheck recovery and export after a change.

## Remaining work

| Area | Evidence and next decision |
| --- | --- |
| More source audio | The active catalog is `voice-profile/finetuning/modes/training/verified-diccion.jsonl`. Its 1,748 training and 65 validation rows are separate from the installed model's original training history. The archive's `sources/confirmed.json` holds 72 additional clips awaiting overlap checks and encoding. Do not append them twice. |
| Sísifo and the three books | Sísifo is the main conversational reference. Exclude music, publishers and alternate narrators in the books. In `sources/`, resume `brio` recognition at missing IDs (77 of 199 saved), `trama` recognition for 26 passing clips, and `hilo` screening (17 of 59 saved). Panels audio03 and audio04 were prepared only. Require independent transcription and speaker checks. Preserve the validation and test units in the trainer. |
| Diction and expression | `training/` holds the weighting plan and 1,748 original timing records stored as JSON strings. In `pauses/`, 51 of 123 Whisper checks and all 123 Cohere checks are present. Resume by matching clip ID, reference hash and sample offset. Only selected audio attempts and measurements are retained. Style estimates on 48 reserved training examples still need testing on generated speech. The corresponding Cinema and Regular diction runs are pending. |
| Renderer changes | `drafts/renderer.patch` is an unapplied experimental diff against `voice-profile/build/`. Compare `drafts/base.json` first. It combines several experiments. Isolate the Spanish abbreviation work first, after the frozen comparison. In 24 matched cases it improved correct targets from 7 to 24. A separate retry test still missed a spoken error. Automatic paired review, timing changes, ending checks and direct CLI key reuse remain drafts. |
| Final tests | `plans/` contains pronunciation, question, Cinema and pause follow-ups. Keep `held-out/prueba-order.json` and `held-out/registro-order.json` sealed until selection. They contain 48 final passages per voice and a separate 48 shared prompts for distinguishing the modes. Retest actual wizard output, local speech review, interrupted-job recovery and chaptered export before promotion. |

## Limits at the stop

The paid review worker closed with empty queues. No experiment or listener assignment was left running. The existing local Voicebox backend was left available. The owner uses a private, ignored `.env.local` on this Mac for optional paid review through the wizard. Do not print or package credentials. Playback needs none.

Free space was below the trainer's 8 GiB requirement. Preserve that guard and check free space again before training. Run synthesis and heavy CPU recognition separately. For the training tests, the repository's small checkpoint fixture simulated sufficient space. The real low-space guard passed its own test. One optional historical 493-phrase recovery fixture was unavailable. The current two-chapter recovery test passed independently.

The private archive is a compact work record. It omits installed weights, databases, complete source books, discarded models, raw agent transcripts, credentials and tool caches. Keep the [local workspace files](README.md#what-to-keep). After future changes, record a new dated handoff and verify it before retiring this one.
