#!/usr/bin/env bash
# Set up the pipeline check: clone open-pi-zero and the author's SimplerEnv fork at pinned commits,
# build their Python environment, download the checkpoint and the tokenizer, and check imports.
# Needs no GPU. Safe to run again: each step skips work that is already done and verified.
#
# Usage: bash setup.sh [--steps clone,venv,tokenizer,checkpoint,check]   (default: all five)
#        bash setup.sh --steps overlay   (stage 1's simulator client: torchvision, pyarrow and a
#                                       serif font in a folder of their own; not in the default)
#        bash setup.sh --steps ycb       (the YCB object pack the stage-2 practice tasks use, 26 MB,
#                                       pinned by sha256; not in the default)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

STEPS="clone,venv,tokenizer,checkpoint,check"
while [ $# -gt 0 ]; do
  case "$1" in
    --steps) STEPS="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
want() { [[ ",$STEPS," == *",$1,"* ]]; }
say() { echo "[setup $(date +%H:%M:%S)] $*"; }
die() { echo "[setup] ERROR: $*" >&2; exit 1; }

say "home=$OPI_PC_HOME cache=$OPI_PC_CACHE steps=$STEPS"
mkdir -p "$OPI_PC_HOME" "$OPI_PC_CACHE"

# Clone REPO into DIR and check out COMMIT. Refuse to touch a clone with local changes, because
# step 1 must run the authors' code unmodified.
pin_clone() {
  local repo="$1" dir="$2" commit="$3"
  if [ ! -e "$dir/.git" ]; then   # a submodule has a .git file, not a folder
    say "cloning $repo"
    git clone --quiet "$repo" "$dir"
  fi
  if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
    die "$dir has local changes; the check needs the unmodified code. Remove the folder and rerun."
  fi
  if ! git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$dir" fetch --quiet origin
  fi
  git -C "$dir" -c advice.detachedHead=false checkout --quiet "$commit"
  [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ] || die "$dir is not at $commit"
  say "$(basename "$dir") at $commit"
}

if want clone; then
  command -v git > /dev/null || die "git not found"
  pin_clone "$OPZ_REPO" "$OPZ_DIR" "$OPZ_COMMIT"
  pin_clone "$SIMPLER_REPO" "$SIMPLER_DIR" "$SIMPLER_COMMIT"
  # The fork's .gitmodules points ManiSkill2_real2sim at the author's fork; its pinned commit is
  # recorded in the SimplerEnv commit itself. Check that it matches pins.env.
  sub="$(git -C "$SIMPLER_DIR" ls-tree HEAD ManiSkill2_real2sim | awk '{print $3}')"
  [ "$sub" = "$MS2_COMMIT" ] || die "SimplerEnv pins ManiSkill2_real2sim at $sub, pins.env says $MS2_COMMIT"
  git -C "$SIMPLER_DIR" submodule --quiet sync
  git -C "$SIMPLER_DIR" submodule --quiet update --init
  pin_clone "$MS2_REPO" "$SIMPLER_DIR/ManiSkill2_real2sim" "$MS2_COMMIT"
fi

if want venv; then
  command -v uv > /dev/null || die "uv not found (https://docs.astral.sh/uv/)"
  [ "$(uname -s)" = Linux ] || die "the environment can only be built on Linux (SAPIEN 2.2.2 ships Linux wheels only)"
  glibc="$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
  say "glibc $glibc (the locked wheels need 2.24 or newer)"
  if [ ! -x "$PY" ]; then
    say "creating venv with a uv-managed Python $PYTHON_VERSION"
    uv venv --quiet --python "$PYTHON_VERSION" --python-preference only-managed "$VENV_DIR"
  fi
  say "installing locked packages (about 6 GB, a few minutes)"
  uv pip sync --quiet --python "$PY" "$PC_DIR/requirements.txt"
  # The authors' install: `uv pip install -e ../SimplerEnv` and `-e ../SimplerEnv/ManiSkill2_real2sim`.
  # Their dependencies are already in the lock, so install without resolving again. Editable
  # installs matter: the simulator finds its scene assets relative to the source folder.
  uv pip install --quiet --python "$PY" --no-deps -e "$SIMPLER_DIR" -e "$SIMPLER_DIR/ManiSkill2_real2sim"
  "$PY" -c "import sys; print('[setup] python', sys.version.split()[0])"
fi

if want tokenizer; then
  [ -x "$PY" ] || die "venv missing; run the venv step first"
  say "downloading the PaliGemma tokenizer files to $TOK_DIR"
  "$PY" - <<PYEOF
import sys
from pathlib import Path
from huggingface_hub import get_token, hf_hub_download

tok_dir = Path("$TOK_DIR")
need = [f for f in "$TOK_FILES".split() if not (tok_dir / f).exists()]
if need and get_token() is None:
    sys.exit(
        "[setup] ERROR: $TOK_HF_REPO is gated. Accept its licence at "
        "https://huggingface.co/$TOK_HF_REPO with your Hugging Face account, then put a read "
        "token in HF_TOKEN or run 'huggingface-cli login' (inside the venv) and rerun."
    )
for f in need:
    hf_hub_download("$TOK_HF_REPO", f, revision="$TOK_HF_REVISION", local_dir=tok_dir)
print("[setup] tokenizer files present in", tok_dir)
PYEOF
fi

if want checkpoint; then
  [ -x "$PY" ] || die "venv missing; run the venv step first"
  say "downloading and verifying the checkpoint in $OPI_PC_CACHE"
  "$PY" - <<PYEOF
import hashlib, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

ckpt = Path("$CKPT_PATH")
marker = ckpt.with_name(ckpt.name + ".sha256-ok")
def stamp(p):
    st = p.stat()
    return f"$CKPT_SHA256 {st.st_size} {int(st.st_mtime)}"
if ckpt.exists() and marker.exists() and marker.read_text().strip() == stamp(ckpt):
    print("[setup] checkpoint already verified:", ckpt)
    sys.exit(0)
if not ckpt.exists() or ckpt.stat().st_size != $CKPT_BYTES:
    print("[setup] downloading $CKPT_FILE (11.77 GB)", flush=True)
    hf_hub_download("$CKPT_HF_REPO", "$CKPT_FILE", revision="$CKPT_HF_REVISION", local_dir=ckpt.parent)
size = ckpt.stat().st_size
if size != $CKPT_BYTES:
    sys.exit(f"[setup] ERROR: checkpoint has {size} bytes, expected $CKPT_BYTES")
print("[setup] hashing checkpoint", flush=True)
h = hashlib.sha256()
with open(ckpt, "rb") as fh:
    for block in iter(lambda: fh.read(1 << 24), b""):
        h.update(block)
if h.hexdigest() != "$CKPT_SHA256":
    sys.exit(f"[setup] ERROR: checkpoint sha256 {h.hexdigest()} does not match pins.env")
marker.write_text(stamp(ckpt) + "\n")
print("[setup] checkpoint verified:", ckpt)
PYEOF
fi

if want check; then
  [ -x "$PY" ] || die "venv missing; run the venv step first"
  say "checking imports and the tokenizer (CPU only)"
  (cd "$OPZ_DIR" && PYTHONPATH="$OPZ_DIR" "$PY" - <<PYEOF
import numpy, sapien, torch, transformers
import mani_skill2_real2sim, simpler_env
from transformers import AutoTokenizer
from src.model.vla.processing import VLAProcessor

print("[setup] torch", torch.__version__, "| transformers", transformers.__version__,
      "| numpy", numpy.__version__, "| sapien", sapien.__version__)
assert numpy.__version__ == "1.26.4" and torch.__version__.startswith("2.5.0"), "versions drifted"
tok = AutoTokenizer.from_pretrained("$TOK_DIR", padding_side="right")
proc = VLAProcessor(tok, num_image_tokens=256, max_seq_len=276, tokenizer_padding="max_length")
out = proc(text=["put carrot on plate"], images=torch.zeros(1, 3, 224, 224, dtype=torch.uint8))
assert out["input_ids"].shape == (1, 276), out["input_ids"].shape
assert proc.image_token_id == 257152, proc.image_token_id  # image_token_index in the eval config
print("[setup] tokenizer and processor OK; input_ids", tuple(out["input_ids"].shape))
PYEOF
  )
fi

if want overlay; then
  # Stage 1's simulator client (stages/01-noise-into-motion/policy/sim_eval.py) runs the tiny
  # policy in this venv, next to the simulator. It also needs torchvision (the policy's ResNet-18)
  # and pyarrow (the stage-0 loader), plus a serif font for the captions of its clips. They go
  # into OVERLAY_DIR, which only that client puts on PYTHONPATH, so the locked venv stays as is.
  # torchvision 0.20.0 is the release built for torch 2.5.0; pyarrow 18.1.0 supports numpy 1.26.
  [ -x "$PY" ] || die "venv missing; run the venv step first"
  if PYTHONPATH="$OVERLAY_DIR" "$PY" -c "import torchvision, pyarrow; assert torchvision.__version__.startswith('0.20.0') and pyarrow.__version__ == '18.1.0'" 2>/dev/null; then
    say "overlay packages already in $OVERLAY_DIR"
  else
    say "installing torchvision and pyarrow into $OVERLAY_DIR"
    uv pip install --quiet --python "$PY" --target "$OVERLAY_DIR" --no-deps "torchvision==0.20.0" "pyarrow==18.1.0"
  fi
  # Crimson Pro, the open-π1 site's body font (SIL Open Font License), from Google Fonts' repository.
  FONT_COMMIT=b632a3237948eb290808b928e6835df565ef8822
  mkdir -p "$OVERLAY_DIR/fonts"
  while read -r sha name; do
    f="$OVERLAY_DIR/fonts/$name"
    if [ ! -f "$f" ] || [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$sha" ]; then
      url_name="${name//\[/%5B}"; url_name="${url_name//\]/%5D}"
      curl -sfL -o "$f" "https://raw.githubusercontent.com/google/fonts/$FONT_COMMIT/ofl/crimsonpro/$url_name" \
        || die "could not download $name"
      [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ] || die "$name does not match its pinned sha256"
    fi
  done <<FONTS
16aa9fb7300a93637da51fac03a071b2ff08b6bbf65f99c794c25f040b58af6a CrimsonPro[wght].ttf
a74dc11dcf2fbb1452064e42395a40a907ca630b49cff86012223785e52b2559 CrimsonPro-Italic[wght].ttf
FONTS
  PYTHONPATH="$OVERLAY_DIR" "$PY" -c "import torch, torchvision, pyarrow; print('[setup] overlay: torch', torch.__version__, '| torchvision', torchvision.__version__, '| pyarrow', pyarrow.__version__)"
fi

if want ycb; then
  # The YCB object scans as converted for ManiSkill2 (models CC BY 4.0, ycbbenchmarks.com), for the
  # stage-2 practice tasks (stages/02-base-vla/practice_tasks.py, which pins the same URL and hash).
  if [ -f "$YCB_DIR/info_pick_v0.json" ] && [ -f "$YCB_DIR/.sha256-ok" ]; then
    say "YCB pack already in $YCB_DIR"
  else
    command -v unzip > /dev/null || die "unzip not found"
    mkdir -p "$(dirname "$YCB_DIR")"
    zip="$(dirname "$YCB_DIR")/mani_skill2_ycb.zip"
    say "downloading the YCB pack (26 MB)"
    curl -sfL -o "$zip" "$YCB_URL" || die "could not download the YCB pack"
    got="$(sha256sum "$zip" | cut -d' ' -f1)"
    [ "$got" = "$YCB_SHA256" ] || die "the YCB pack's sha256 is $got, pins.env says $YCB_SHA256"
    rm -rf "$YCB_DIR"
    unzip -q "$zip" -d "$(dirname "$YCB_DIR")"
    rm -f "$zip"
    echo "$YCB_SHA256" > "$YCB_DIR/.sha256-ok"
    say "YCB pack in $YCB_DIR"
  fi
fi

say "done"
