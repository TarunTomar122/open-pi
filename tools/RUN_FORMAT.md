# Run data format

The run page (`docs/run.html`) shows one training run: a run card, charts, input and output examples, simulator clips and the architecture. It reads a small snapshot of the run, written by the training job and published every few hours by `tools/publish_run.sh`.

## Where the data lives

- **Published:** the `run-data` branch of this repository. It holds only the latest snapshot, as a single commit that is force-pushed each time, so the main branch's history stays small. The page reads it from `https://raw.githubusercontent.com/TarunTomar122/open-pi/run-data/`. That host sends `access-control-allow-origin: *` and caches files for up to 5 minutes.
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
- `rollouts`: short simulator clips, one success and one failure per checkpoint, labelled on the page with the step.

## Size limits

`publish_run.sh` keeps the snapshot small:

- `metrics.jsonl` is thinned when it passes 2,000 lines: every line with `val` or `eval` is kept, the last 200 lines are kept, and the rest are sampled evenly.
- Only `.json`, `.jsonl`, `.png`, `.jpg`, `.jpeg` and `.gif` files are copied.
- A GIF over 1 MB is left out with a warning. Keep clips short: about 3 seconds at 10 frames a second and 256 pixels.
- If the snapshot is still over 20 MB, nothing is published.

## Privacy

The branch is public. `publish_run.sh` scans every file before it pushes:

1. Generic patterns kept in this repository (`tools/leak_patterns.txt`): home-folder paths such as `/home/` and `/Users/`, email addresses, IP addresses, private-key headers and access tokens.
2. A private pattern file outside the repository, named by the `OPI_LEAK_PATTERNS` environment variable: one pattern per line for names that must never appear in public, such as people and machines. Those names are never written into this repository.

If either scan matches anything, nothing is pushed and the script exits with an error. So write run ids, notes and messages without names, paths or machine details.
