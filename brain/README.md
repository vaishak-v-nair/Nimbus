# Nimbus Brain

This folder is Nimbus's own knowledge. Open it in Obsidian (Open folder as vault →
`E:\PA\brain`) and everything you write here becomes searchable by voice:

> "Hey Nimbus, what do I know about the router design?"
> "Check my notes on the video pipeline."

Nimbus also reads your Second Brain vault (`E:\Second Brain`) read-only, so one
question searches everything you've ever written down. If nothing covers a question,
it says so — it never invents an answer inside your own notes.

## How it stays yours

- **Private by construction**: this folder is gitignored. Nothing here is ever
  committed or published.
- **Local by construction**: retrieved note text is spoken aloud directly and never
  sent to a hosted model (Class L, same rule as your saved notes).
- **Plain markdown**: no database, no lock-in. Move it, sync it, edit it anywhere.

## Suggested layout (make it your own)

- `knowledge/` — facts, references, how-things-work
- `projects/` — one note per ongoing project
- `journal/` — Nimbus's daily notes land here (`add_note` by voice)
- `skills/` — routines you teach Nimbus, written down

Add another vault to the index with the environment variable
`NIMBUS_BRAIN_EXTRA=path1;path2`.
