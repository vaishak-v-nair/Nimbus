# Voice clones

Nimbus can clone a voice from a short reference sample and speak in that timbre —
locally, $0, offline. This folder is where reference audio lives.

## How to add a clone

1. Install the backend once: `uv run scripts/setup_voice_clone.py`
2. Make a folder here named for the voice, e.g. `voices/clones/butler/`
3. Put **6–10 seconds** of clean speech (one speaker, no music) at
   `voices/clones/butler/reference.wav`
4. Set Nimbus's voice to `clone:butler` — or stack the cinematic DSP on top with
   `fx:sovereign:clone:butler`

The first time you use a clone, the model downloads once (~1.8 GB), then runs offline.

## The rights, plainly

The pipeline reads the reference **you** place. It never downloads or fetches a voice.

Cloning a real person's voice — an actor from a film, a public figure, anyone — is
your decision. For private, personal use on your own machine it's yours to make.
**Publishing** a cloned real voice (posting a reel, shipping a product) is a different
thing with real legal exposure — that's on you, not the tool. The XTTS model is also
non-commercial-licensed, so a cloned voice can't ship in a paid release regardless.

If you want a distinctive AI voice with none of that baggage, Nimbus's own
`sovereign` / `jarvis` / `gravitas` voices are original, yours, and free forever.

*(This folder's contents are gitignored — reference audio never enters the repo.)*
