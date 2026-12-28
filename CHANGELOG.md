# Changelog

## 0.1.0

The first version meant for someone other than its author.

- **Install by double-click**, with a setup page that checks your key and your microphone.
- **One command**, `nimbus`: start, stop, setup, doctor, autostart, update, uninstall.
- **Security: websites could read your conversations.** The window's local data server
  answered any page open in the browser. It now answers only the Nimbus window.
- **Security: updated libraries** with known flaws, two of them critical (brotli, certifi).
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
