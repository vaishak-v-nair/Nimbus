# Changelog

## 0.1.0

The first version meant for someone other than its author.

- **Install by double-click**, with a setup page that checks your key and your microphone.
- **One command**, `nimbus`: start, stop, setup, doctor, autostart, update, uninstall.
- **Security: websites could read your conversations.** The window's local data server
  answered any page open in the browser. It now answers only the Nimbus window.
- **Security: updated libraries** with known flaws, two of them critical (brotli, certifi).
- **Fixed:** a clean install could not start; three required libraries were never declared.
- **Smaller:** about 0.5 GB of libraries instead of 5.4 GB. Training is now an extra.
- **Corrected:** remembered facts that fit a question are sent with it to the online model.
  The README said otherwise. Setup now lets you turn that off.
- Without a capable NVIDIA card, a smaller hearing model is used.
- `NIMBUS_BRAIN_EXTRA` no longer has a default; set it to search other note folders.
