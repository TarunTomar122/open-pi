# Stage 2 on a rented GPU machine

These scripts run the v1 chain of stage 2 on a rented GPU machine that we reach over SSH. The machine is a plain Ubuntu box with an NVIDIA driver, sudo and a large local disk. Each command runs one milestone and then stops. We read the result and start the next one by hand. The work runs in a tmux session, so a dropped connection changes nothing.

| File | Runs on | What it does |
|---|---|---|
| `box.sh` | laptop | `setup`, `start`, `wait`, `status`, `logs`, `summary`, `stop`, `attach` |
| `wait.sh` | laptop | waits until a milestone ends, then prints its summary (meant for the background) |
| `setup.sh` | machine (piped over SSH by `box.sh setup`) | system packages (git, tmux, a compiler for `--compile`, the Vulkan and GL libraries for the simulator), uv, a check of the GPU and the disks |
| `run.sh` | machine, in tmux | one milestone per call (below) |
| `hf_runs.py` | machine | backs runs up to a public Hugging Face model repository, cleaned of anything private, and brings them back |
| `pipeline_tools.py` | machine | small helpers for `run.sh`: the gate verdict, the eval line, the nan check, the bf16 copy |
| `fetch_v2.sh` | machine, in the background at the lowest priority | fetches, packs and cleans the v2 robot data one source at a time once `~/opi-job/state/fetch_v2.on` exists; nothing waits on it |

## Milestones

| After `box.sh start HOST --` | What it does | Marker key |
|---|---|---|
| `bench` | 30 steps of 2a without `--compile` and 30 with it, reporting samples per second and peak memory | `bench` |
| `2a` | stage 2a (2,000 steps), then the gate | `2a` |
| `2b --to N` | plain 2b from 2a's `final.pt`, up to step N. A larger N continues the same run, so 5000, then 10000, then 30000 matches one long run | `2b-N` |
| `video --to N` | stage 3: 2b with `--video`, from the same 2a checkpoint, seed and data order | `video-N` |
| `eval 2b:N [--full]` | the SimplerEnv eval of a checkpoint (`2b:N`, `video:N` or a path). Quick is 4 tasks × 24 layouts; `--full` runs that with 3 seeds | `eval-2b-N-quick` or `-full` |
| `rollouts` | practice rollouts for stage 5. This is not written yet, so it fails at once with `"todo": true` | `rollouts` |

Each milestone ends by writing a marker, `~/opi-job/state/<key>.done` or `<key>.failed`, and a summary, `<key>.json`. The summary holds the steps, the last losses, the timing, the gate numbers or eval success rates, and the reason for any failure. Each eval also adds one JSON line to `state/evals.jsonl`. The state folder is copied to Hugging Face as well, so a new machine knows what is done.

The first milestone also prepares the machine; later ones skip this step. It restores every set that 2a and 2b read with `hf_backup.py restore`, about 120 GB, and checks them with `hf_backup.py verify`. During the download it fetches the pinned weights and checks the GPU with a bf16 matrix product. It then builds the simulator environment in the background at low priority, along with the FAST codes if the restore did not bring them. 2b waits for the codes, and an eval waits for the simulator.

These safety stops end a milestone and put the reason in its JSON:

- A loss turns nan or inf. The last good checkpoint is kept.
- The 2a gate fails. 2b and video then refuse to start unless given `--force`.
- A run keeps running out of memory after the micro-batch has been halved three times.

An eval at 10,000 steps or more whose overall success is below 0.05 gets `"below_min_sr": true` (settings `MIN_SR` and `MIN_SR_FROM`).

`--compile` stays off unless `box.sh start` is given `--compile`.

The micro-batch depends on the card's memory, unless `--micro-batch` sets it:

| Card memory | Micro-batch |
|---|---|
| 75 GB or more | 64 |
| 45 GB | 32 |
| 30 GB | 16 |

The batch stays 256. On cards of compute capability 10 or higher, the job takes PyTorch from the CUDA 13 index, since the pinned version has no CUDA 12.6 build for them.

## Backups and resuming

Each run writes `ckpt/latest.pt` every 30 minutes. `hf_runs.py push` uploads whatever changed to the public model repository `<user>/open-pi-runs`, under `<run id>/`. The repository is public from the first day, since we release the weights anyway:

- **When:** every 30 minutes, at the end of a milestone, and when the job is stopped.
- **What:** the checkpoint, the gate files, `results.json`, the run page (metrics) and the job log.
- **`final.pt`:** goes up when a milestone reaches its step.
- **Not uploaded:** `baseline.pt` stays on the machine; the gate needs only `gate-baseline.json`.

At each step where a 2b or video milestone stops, the job also keeps a bf16 copy of the weights (`eval-ckpt/stepN.bf16.pt`). An eval can still use it after the run has moved on.

Each milestone first pulls what the repository holds for its run, so the same command continues where the last machine stopped. `box.sh stop` saves a checkpoint, uploads it and ends. Starting the same milestone again resumes it.

Approximate sizes:

| File | Size |
|---|---|
| 2a `latest.pt` (weights and optimiser) | ~22 GB |
| 2a `final.pt` | ~8 GB |
| 2b `latest.pt` | ~28 GB |
| 2b `final.pt` | ~10 GB |
| video `latest.pt` | ~31 GB |
| a bf16 eval copy | ~5 GB |

The repository is capped at `OPI_RUNS_CAP_GB` (default 500 GB; two runs side by side, each with a latest.pt of 31 to 36 GB and their bf16 eval copies, passed 250 GB on 24 Dec). Before a large upload that would go over the cap, the job takes these steps in order:

1. It deletes the remote files the upload replaces.
2. It deletes the oldest bf16 eval copies, keeping the newest one of each run.
3. If it is still over, it leaves the large file on the machine for now and says so in the log.

After a large file is replaced, the repository's history is squashed so that old checkpoints do not pile up.

### Nothing private goes up

Every file is cleaned on its way up. The copy on the machine stays as it is.

- **Text files** (logs, JSON, the run page): every match of the leak patterns becomes `[removed]`. The patterns come from `tools/leak_patterns.txt` and the private pattern file `~/.config/open-pi/private-patterns.txt`. The same happens to home folders, the machine's host name and user name, GPU model names, e-mail and IP addresses, and host names other than a few public sites.
- **Checkpoints:** a `.pt` file is a zip holding a small pickle and the tensors. The pickle stores the training settings, which include folder paths. The job cleans the strings in that pickle the same way, without unpickling it, and copies the tensors byte for byte. The result still loads with `torch.load`, with or without `mmap`. A 28 GB checkpoint takes about half a minute to copy, and one with nothing to clean goes up unchanged.
- **Images, videos and arrays** go up as they are. Other binary files are left out.

`box.sh setup` copies the private pattern file to the machine the same way as the token. Without it, the machine uploads no text files, only checkpoints, and says why in the log.

The Hugging Face token and the private pattern file go from the laptop over SSH, on standard input, into `~/.config/open-pi/` (mode 600). They never appear on a command line, in a log or in the repository.

## Commands

HOST is any name SSH knows, such as a `Host` block in `~/.ssh/config`, or set `OPI_BOX`. The commit to run must be on GitHub, including this folder.

```bash
B=stages/02-base-vla/box
$B/box.sh setup HOST --ref main            # packages, uv, the repo, the token and patterns (--data DIR if the big disk is not under ~)
$B/box.sh start HOST --smoke -- 2a         # optional: a few minutes on the CPU to check the plumbing
$B/box.sh start HOST --reset-settings -- bench
$B/wait.sh HOST bench
$B/box.sh start HOST -- 2a
$B/wait.sh HOST 2a > wait-2a.log 2>&1 &    # exits 0 done, 1 failed, 2 stalled, 3 stopped, 4 unreachable
$B/box.sh start HOST -- 2b --to 5000
$B/box.sh start HOST -- eval 2b:5000
$B/box.sh start HOST -- 2b --to 10000      # then eval 2b:10000, 2b --to 30000, eval 2b:30000 --full
$B/box.sh start HOST -- video --to 5000
$B/box.sh status HOST                      # also: logs, summary, stop, attach
```

`box.sh start` refuses to begin while another milestone is running. Settings given to `start` (`--set KEY=VALUE`, `--micro-batch N`, `--compile`, `--data DIR`) are saved in `~/opi-job/job.env` and apply to later starts too; `run.sh` lists every key. Add `--dry-run` to any command to see what it would run.
