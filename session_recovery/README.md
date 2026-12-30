# Voicebox · save 6

**Development paused on 30 December 2026.** Regular, Cinema and Podcast are installed. Regular is selected. For the latest verified setup, keep this working folder on the Mac. The files here can be read without the original chat, a Codex account or a checkpoint service.

## Listen now

The player, recordings and voice settings live on the Mac. Open these links from the original project folder. GitHub holds the instructions and file checksums only.

[Open the offline player](../voice-profile/finetuning/modes/diccion/index.html#juntas-capitulo-1) in a browser and select **Oír las tres**. The player contains the earlier listening study. For the new two-chapter test, open one of these local files in an audiobook player.

| Voice | Sample | Intended use | Pause scale |
| --- | --- | --- | --- |
| Regular | [El faro · Regular](private/El-faro-Regular.m4b) | General narration | 0.50 |
| Cinema | [El faro · Cinema](private/El-faro-Cinema.m4b) | Scenes and dialogue | 0.65 |
| Podcast | [El faro · Podcast](private/El-faro-Podcast.m4b) | Conversational delivery | 0.75 |

The voices share the Regular V2 model. Each has its own timing and review reference. Listen across the pause after the opening question. A single sentence can sound the same in each mode.

## Make an audiobook

From the project root on this Mac, run

```sh
python3 voice-profile/build/make_audio.py
```

Choose **New audiobook**, select the voices and a source, then try a demo with local review. Use **Resume** in the wizard for an existing book. [The operating guide](../docs/AUDIOBOOKS.md) covers storage checks and exports. Listening, local synthesis and local review work without a paid API key.

## Continue development later

Give a future assistant access to this working folder. Paste the following message.

> Resume Voicebox from session_recovery/RESUME.md and session_recovery/state.json. Check the current installation against the saved state before changing anything. Preserve local edits and keep the three installed voices available. Explain any differences and start with the unfinished Podcast comparison. Keep source audio private. Do not repeat the old deletion, start a timed run, publish changes or spend API credits on the authority of these notes.

The [development notes](RESUME.md) describe what worked, what is experimental and where to resume. [state.json](state.json) records the measured results and file identities. Run `python3 session_recovery/verify.py` from the project root for a read-only check.

## What to keep

- **On the same Mac**, keep the project including `voice-profile/`, `data/` and `session_recovery/private/`. Deleting assistant history does not remove these files. Keep the original books and Sísifo episodes in their existing library.
- **To move the project**, follow [the backup guide](../README.md#backup-and-relocation) and [the voice inventory](../voice-profile/README.md). Save the working files in all three checkouts, including uncommitted changes. Copy the database and associated files consistently with Voicebox stopped. Recheck absolute model paths and rebuild the Python environments on the destination. A Git clone alone omits the local voices, data and private recovery files.
- **To share context**, start with the two Markdown files and `state.json`. Keep the private subfolder, original recordings, database and local credentials on the trusted machine. Never paste the contents of `.env.local` into a chat.
