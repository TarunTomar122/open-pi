# Run data format

The run page (`docs/run.html`) shows one training run: a run card, charts, input and output examples, simulator clips and the architecture. It reads a small snapshot of the run, written by the training job and published every few hours by `tools/publish_run.sh`.

## Where the data lives

- **Published:** the `run-data` branch of this repository. It holds only the latest snapshot of each run, as a single commit with no history that is force-pushed each time, so neither branch grows with every picture. The page reads it from `https://raw.githubusercontent.com/TarunTomar122/open-pi/run-data/`. That host sends `access-control-allow-origin: *` and caches files for up to 5 minutes.
- **Local:** `docs/runs-local/`, with the same layout. It is git-ignored. When the page is served from `localhost` it looks there first, then on the branch. Add `?local=1` to force the local folder, or `?src=remote` to force the branch.

## Layout

```
index.json                    which run is current
runs/<run id>/run.json        facts that do not change during the run
runs/<run id>/status.json     where the run is now
runs/<run id>/metrics.jsonl   one JSON object per logged step
runs/<run id>/samples/        a few pictures and clips per checkpoint
runs/<run id>/samples/index.json
```

A run id uses lowercase letters, digits and dashes, for example `s1-tiny-2026-12-22`.

### index.json

```json
{ "current": "s1-tiny-2026-12-22", "published": "2026-12-22T14:00:00Z" }
```

### run.json

```json
{
  "id": "s1-tiny-2026-12-22",
  "stage": 1,
  "stage_name": "Turning noise into motion",
  "title": "Tiny policy on Bridge",
  "model": "Tiny flow-matching policy",
  "params": "about 36M",
  "cards": 1,
  "card": "48 GB card",
  "started": "2026-12-22T09:00:00Z",
  "total_steps": 60000,
  "batch_size": 256,
  "data": "All of Bridge (53,192 episodes)",
  "starts_from": "random weights",
  "losses": [ { "key": "flow", "label": "Flow matching" } ],
  "architecture": "tiny",
  "highlight": ["image", "transformer"],
  "notes": "One short paragraph in plain words.",
  "fake": false
}
```

- `card` describes the hardware only as a memory size, such as `"48 GB card"`. Never name the GPU model, the machine or the cluster.
- `losses` lists the training losses to chart, in order. The usual keys are `flow` (flow matching, the action expert), `fast` (FAST action tokens, the language model) and `text` (image-text examples).
- `architecture` picks the drawing on the page: `"tiny"` for the stage 1 policy, `"base"` for stages 2 to 6. `highlight` names the parts this run trains. For `base` the parts are `vision`, `projector`, `lm`, `fast`, `expert`, `video`, `subtask`, `value`. For `tiny` they are `image`, `text`, `transformer`. If `highlight` is missing, the page picks the parts the stage adds.
- `fake: true` puts a clear "made-up example" banner on the page. Only the local example run uses it.

### status.json

```json
{
  "step": 21400,
  "total_steps": 60000,
  "status": "training",
  "updated": "2026-12-22T14:00:00Z",
  "eta": "2026-12-23T08:30:00Z",
  "message": "Optional short line, for example: evaluating checkpoint 20000"
}
```

`status` is one of `training`, `evaluating`, `done`, `failed`. Times are UTC in ISO 8601 with a `Z`. The page marks the run **stale** when `updated` is more than 8 hours old and the run is not done or failed.

### metrics.jsonl

One JSON object per line, in step order. Every field except `step` is optional, so a line can carry training losses, a validation result, a simulator result, or several of these.

```json
{"step": 100, "time": "2026-12-22T09:05:00Z", "loss": {"flow": 0.91}, "lr": 1.2e-5}
{"step": 2000, "time": "2026-12-22T10:10:00Z", "val": {"flow": 0.42}}
{"step": 5000, "time": "2026-12-22T11:40:00Z", "eval": {"split": "practice", "success": 0.12, "episodes": 96, "tasks": {"put carrot on plate": 0.17}}}
```

- `loss`: training losses by key, averaged over the steps since the last line.
- `val`: losses on held-out Bridge episodes, by the same keys.
- `eval`: simulator success rate for a checkpoint. `split` is `practice` (layouts kept apart from the test, used during training) or `test` (the standard test). Publish `test` numbers only once the run is finished.

### samples/

A few files per checkpoint, in a folder per checkpoint, listed in `samples/index.json`:

```json
{
  "checkpoints": [
    {
      "step": 20000,
      "examples": [
        {
          "image": "step020000/example-0.jpg",
          "instruction": "put carrot on plate",
          "dims": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
          "true": [[0.01, 0.0, -0.02, 0.0, 0.0, 0.01, 1.0], "... 8 rows in all"],
          "pred": [[0.01, 0.0, -0.01, 0.0, 0.0, 0.01, 1.0], "... 8 rows in all"]
        }
      ],
      "rollouts": [
        { "gif": "step020000/success.gif", "task": "put carrot on plate", "success": true, "split": "practice" },
        { "gif": "step020000/failure.gif", "task": "put eggplant in basket", "success": false, "split": "practice" }
      ]
    }
  ]
}
```

- `examples`: a camera frame (JPEG or PNG, about 256 pixels) with its instruction, and the 8-step action chunk the model predicted next to the recorded one. The page plots one small chart per action dimension.
- `rollouts`: short simulator clips, labelled on the page with the step and the result. Practice clips can show one success and one failure. For the test, `stages/01-noise-into-motion/policy/sim_eval.py` adds one clip per task: the first test layout, whether it worked or not, so the clips never pick the good cases.

A simulator test also leaves its summary next to `run.json`, as `sim-eval-<tag>.json` (for example `sim-eval-step020000-quick.json`): the success rate of every task and layout, the protocol and the software versions. Its `eval` line in `metrics.jsonl` carries two more fields, `sim` (which simulator) and `protocol` (`quick` for 24 layouts with one seed, `full` for three seeds). A stage-2 run with a test-time action ensemble (`sim_client.py --ensemble adaptive|vote`) adds its own line for the same step, next to the plain one, with `ensemble`, `query_every`, `alpha`, `ensemble_horizon`, `vote_tau` and `gripper_rule`. Its summary is `sim-eval-<tag>-<ensemble>.json`, and it leaves the step's clips as they are. A line without `ensemble` executed the chunks as they came (`none`). The other inference options work the same way: a run with `noise` (`episode` or `zero`), `gripper_hysteresis` (`[LO, HI]`) or `center_crop` (the share of the area kept) set has its own line with those fields, and a line without them ran the defaults. A run with another step limit (`--max-steps`) is a different protocol and has no line.

## Publishing

A training job publishes its run folder (the one that holds `run.json`) like this:

```
OPI_LEAK_PATTERNS=~/.config/open-pi/private-patterns.txt \
  tools/publish_run.sh "$OUT/runs/$RUN_ID" || true
```

The `|| true` matters: a failed publish must never stop training. The script needs only `bash`, `git` and `ssh`; it uses `python3` too when it is there, to check that JSON files parse and to read picture metadata. It prints nothing when it succeeds. `-v` says what it does, `--dry-run` builds and scans the snapshot without pushing, and `--force` ignores the rate limit.

What it does, in order:

1. It skips the run if the last push was less than `OPI_PUBLISH_EVERY_MIN` minutes ago (default 60). Use `--force` for the last publish of a run.
2. It updates a persistent clone of `run-data` in `~/.cache/open-pi-run-data` (`OPI_CACHE`) from the remote, so other runs on the branch are kept.
3. It replaces `runs/<run id>/` with the allowed files from the run folder and sets the run as current in `index.json`.
4. It checks the size limits and scans for leaks (below). If either fails, nothing is pushed.
5. It makes one commit with no parent and force-pushes it to `run-data`.

It pushes over SSH with the deploy key `~/.ssh/open-pi-deploy` (`OPI_DEPLOY_KEY`) to `git@github.com:TarunTomar122/open-pi.git` (`OPI_REMOTE`). If port 22 is blocked, it tries port 443 on `ssh.github.com`. Exit codes: 0 published or skipped by the rate limit, 1 usage or setup error, 2 leak found, 3 over a size limit, 4 git or network error.

`tools/run_logger.py` is a small class a training script can use instead of writing these files by hand. It appends to `metrics.jsonl`, keeps `status.json` and `samples/index.json` up to date, and runs `publish_run.sh` in the background every 3 hours and once more when the run ends. `tools/test_publish_run.sh` tests the publish script against a local stand-in repository.

## Size limits

`publish_run.sh` keeps the snapshot small:

- `metrics.jsonl` is thinned when it passes 2,000 lines: every line with `val` or `eval` is kept, the last 200 lines are kept, and the rest are sampled evenly.
- Only `.json`, `.jsonl`, `.png`, `.jpg`, `.jpeg` and `.gif` files are copied. Hidden files, links and names with characters other than letters, digits, dots, dashes and underscores are skipped.
- A GIF over 1 MB is left out with a warning. Keep clips short: about 3 seconds at 10 frames a second and 256 pixels. Longer clips fit when they skip frames, as the simulator client's do.
- Version numbers with four parts (such as `4.11.0.86`) look like IP addresses to the leak scan, so JSON files should give three.
- Any other file over 5 MB stops the publish.
- If all runs on the branch together pass 20 MB, the runs updated longest ago are removed from the branch. If the current run alone is over 20 MB, nothing is published.

Each limit can be changed with an environment variable, listed at the top of the script.

## Privacy

The branch is public. Before every push, `publish_run.sh` scans the whole branch: the contents of every JSON file, the metadata of every picture and clip (EXIF, XMP, comments, PNG text chunks, GIF extensions and any bytes after the image ends), and every file name. It uses two pattern files, each with one extended regular expression per line, matched without regard to case:

1. Generic patterns kept in this repository (`tools/leak_patterns.txt`): home-folder and shared-disk paths such as `/home/` and `/Users/`, email addresses, IPv4 addresses, private-key headers and access tokens.
2. A private pattern file outside the repository, named by the `OPI_LEAK_PATTERNS` environment variable: names that must never appear in public, such as people, machines and hardware. Those names are never written into this repository. The script refuses to run if the variable is not set or the file cannot be read.

If either scan matches anything, nothing is pushed and the script exits with code 2. It reports the file and the pattern's line number, never the matched text. So write run ids, notes and messages without names, paths or machine details.
