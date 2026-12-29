# Changelog

## 0.1.0

The first version meant for someone other than its author.

- **Install by double-click**, with a setup page that checks your key and your microphone.
- **One command**, `nimbus`: start, stop, setup, doctor, autostart, update, uninstall.
- **Security: websites could read your conversations.** The window's local data server
  answered any page open in the browser. It now answers only the Nimbus window.
- **Security: updated libraries** with known flaws, two of them critical (brotli, certifi).
- **You can talk over it.** It stops, listens, and remembers only what it had said aloud. A
  cough or a "mm-hm" pauses it, then it carries on. It never takes its own voice for a "confirm".
- **Smaller:** old experiments and one-off scripts are gone, and the hearing and voice code moved
  out of a test script into `nimbus/speech.py`.
- **Fixed: a spoken "confirm" was ignored.** Speech recognition writes "Confirm." and the
  full stop made it look like a stray sound, so nothing risky could be approved by voice.
- **Fixed: asking about your notes read raw code aloud.** It now reads the note.
- **Privacy fix:** a note or reminder read aloud was sent to the online model with your next
  question. It now stays on the PC. Asking for your notes no longer uses a model at all.
- **The reception demo asks one model only**, the one that has been scored for it. It asks
  again if that model is busy, and keeps a request tucked behind a question.
- **A second job for the same engine:** a GP reception demo, with its test results, in `demo/`.
- **You set the limits, by voice:** "look but don't touch", "ask me first", and "you can
  use my computer again". `nimbus activity` lists what it did.
- **More control:** close a window, scroll, shortcuts, lock the PC, open a settings page,
  say what is open, and find, move, copy, rename and undo with files by name.
- **Security: `open_app` could run any program, script or network file** the AI named, with
  no question. It now opens apps by name, and websites.
- **Security: a yes was not tied to the button it was about**, and never lapsed. Now both.
- **Security: text on a web page could prompt an action.** Anything you did not say waits.
- **Security: it could type into terminals and password boxes** with a single command.
- **Security: on a second drive, other Windows accounts could read your keys and memory.**
- **Deleted files go to the Recycle Bin.** They used to be gone for good.
- **Fixed:** a clean install could not start; three required libraries were never declared.
- **Faster replies.** On a busy PC, about 2.7 s from your last word to the first sound,
  against 4.7 s before. It hears you during the pause, voices the first sentence while the
  rest is being written, and sends a quarter of the text for a typical command, so the free
  AI limits last longer. Measure yours with `scripts/bench_live.py`.
- **Smaller:** about 0.5 GB of libraries instead of 5.4 GB. Training is now an extra.
- **Corrected:** remembered facts that fit a question are sent with it to the online model.
  The README said otherwise. Setup now lets you turn that off.
- **Fixed:** in a source checkout, `nimbus` no longer replaces libraries the training extra needs.
- Without a capable NVIDIA card, a smaller hearing model is used.
- `NIMBUS_BRAIN_EXTRA` no longer has a default; set it to search other note folders.
