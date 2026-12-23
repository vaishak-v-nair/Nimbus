# The sandbox computer (optional)

Runs [NVIDIA-Labs Open Computer Agent (NOCA)](https://github.com/NVIDIA/NOCA) in a sealed
Ubuntu on this PC and lets Nimbus hand it long web jobs: *"in the sandbox, find the three
cheapest 16 GB laptops"*. Nimbus asks for "confirm" once, then reports back when it ends.

NOCA is NVIDIA's work, Apache-2.0. It is downloaded from NVIDIA's signed releases and is not
bundled here. Pinned: v0.0.2-dev-v1, a pre-release (0.0.1 cannot link a sandbox on Linux,
[NVIDIA/NOCA#102](https://github.com/NVIDIA/NOCA/issues/102)).

## Install

Needs WSL2, about 8 GB on the chosen drive, 3 GB of free memory while a job runs, and
`GOOGLE_AI_STUDIO_KEY` or `OPENROUTER_KEY` (better both) in `.env`. From the repository root, in Git Bash:

```bash
export MSYS_NO_PATHCONV=1
wsl --install Ubuntu-24.04 --name noca --location 'E:\WSL\noca' --no-launch
as() { wsl -d noca -u "$1" --exec bash -s < "scripts/noca/$2"; }
as root root.sh; wsl --terminate noca        # seals it off; needs the restart to take
as root target.sh; as desk desktop.sh; as noca user.sh
wsl --terminate noca; as root register.sh; as noca route.sh
for f in nimbus-noca nimbus-models; do
  wsl -d noca -u root --exec bash -c "cat > /tmp/$f; install -m 755 /tmp/$f /usr/local/bin/; rm /tmp/$f" < scripts/noca/$f
done
uv run scripts/test_noca.py --live "Open example.com and tell me the main heading"
```

`NIMBUS_NOCA=0` hides the tool. `wsl --unregister noca` deletes all of it.

## What seals it

A WSL distro is not a sandbox by default. Each of these was tried from the agent's account
and worked until it was closed (Dec 2026):

| Way out | Closed by |
|---|---|
| `C:`, `D:`, `E:` mounted at `/mnt` | `automount` off |
| `sudo mount -t drvfs C:` | the agent's account, `desk`, has no admin rights and no Docker |
| Windows display, clipboard and **microphone** at `/mnt/wslg` | detached at boot |
| The model router, which would spend your free allowance | firewall: `desk` cannot reach it |
| Your router and other devices | firewall: `desk` reaches the internet only |

Starting Windows programs (`/run/WSL`) is off, and its channel is root-only as well.

`desk` gets admin rights while `register.sh` installs NOCA's services, before any agent
runs, and loses them however that ends.

What is NOT sealed: `desk` has the open internet, and a page it reads can try to mislead it.
Do not sign in to anything in there. The job's wording and pictures of that private desktop
go to whichever free model answers: Google's, or one behind OpenRouter. NOCA itself never
holds your keys, only a token made up for that job.
