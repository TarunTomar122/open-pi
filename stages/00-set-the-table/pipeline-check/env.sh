# Shared settings for the pipeline check. Source it; do not run it.
# shellcheck disable=SC2034  # the variables are used by the scripts that source this file
# Every path can be overridden by setting the variable before sourcing.

PC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PC_DIR/../../.." && pwd)"
# shellcheck source=pins.env
source "$PC_DIR/pins.env"

# Where the two clones and the Python environment live (kept apart from this project's own env).
export OPI_PC_HOME="${OPI_PC_HOME:-$HOME/open-pi-envs/openpizero}"
# Where the checkpoint (11.77 GB) and the tokenizer files are downloaded.
export OPI_PC_CACHE="${OPI_PC_CACHE:-$OPI_PC_HOME/cache}"
# Where results go. outputs/ is git-ignored.
export OPI_PC_OUT="${OPI_PC_OUT:-$REPO_ROOT/outputs/pipeline-check}"

OPZ_DIR="$OPI_PC_HOME/open-pi-zero"
SIMPLER_DIR="$OPI_PC_HOME/SimplerEnv"
VENV_DIR="$OPI_PC_HOME/venv"
PY="$VENV_DIR/bin/python"
# Extra packages for stage 1's simulator client (setup.sh --steps overlay), kept out of the
# locked venv and put on PYTHONPATH only by the jobs that need them.
OVERLAY_DIR="$OPI_PC_HOME/overlay-s1"
# The YCB object pack of the stage-2 practice tasks (setup.sh --steps ycb); practice_envs.py reads
# it. ManiSkill2's conversion of the YCB scans (models CC BY 4.0) from the haosulab/ManiSkill2
# dataset on Hugging Face at a pinned revision. Not part of the pipeline check's pins.
export OPI_YCB_DIR="${OPI_YCB_DIR:-$OPI_PC_HOME/assets/mani_skill2_ycb}"
YCB_DIR="$OPI_YCB_DIR"
YCB_URL=https://huggingface.co/datasets/haosulab/ManiSkill2/resolve/a1988e0918a9a1f2a9cb46ad7984efc3d422ac63/data/mani_skill2_ycb.zip
YCB_SHA256=1551724fd1ac7bad9807ebcf46dd4a788caed5c9499c1225b9bfa080ffbefcb3
CKPT_PATH="$OPI_PC_CACHE/$CKPT_FILE"
# open-pi-zero's eval config reads the tokenizer from ${TRANSFORMERS_CACHE}/paligemma-3b-pt-224.
TOK_DIR="$OPI_PC_CACHE/paligemma-3b-pt-224"
export TRANSFORMERS_CACHE="$OPI_PC_CACHE"

# The four standard Bridge tasks, in the order of the published table.
PC_TASKS=(widowx_carrot_on_plate widowx_put_eggplant_in_basket widowx_spoon_on_towel widowx_stack_cube)

# Vulkan: SAPIEN 2 draws images through Vulkan, which needs an NVIDIA "ICD" file that tells the
# Vulkan loader where the driver is. If the machine has none, preflight.py writes one under
# OPI_PC_HOME/vulkan, and later runs pick it up here.
_pc_have_system_icd() {
  local d
  for d in /usr/share/vulkan/icd.d /etc/vulkan/icd.d /usr/local/share/vulkan/icd.d; do
    compgen -G "$d/nvidia*.json" > /dev/null && return 0
  done
  return 1
}
if [ -z "${VK_ICD_FILENAMES:-}" ] && ! _pc_have_system_icd && [ -f "$OPI_PC_HOME/vulkan/nvidia_icd.json" ]; then
  export VK_ICD_FILENAMES="$OPI_PC_HOME/vulkan/nvidia_icd.json"
fi

# uv: copy files into the venv (the uv cache and the venv may sit on different file systems).
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
