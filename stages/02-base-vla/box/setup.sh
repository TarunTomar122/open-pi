#!/bin/bash
# One-time setup of a fresh Ubuntu GPU machine for job.sh. box.sh setup pipes this over SSH
# (ssh HOST bash -s < setup.sh); it needs sudo without a password. Safe to run again.
set -euo pipefail
echo "== $(lsb_release -ds 2>/dev/null || uname -sr) | $(nproc) cpus | $(free -g | awk '/Mem:/{print $2}') GB memory"
sudo -n true 2>/dev/null || { echo "setup.sh: sudo needs a password here; run the apt-get line below by hand"; exit 1; }

# git and tmux for the job, a compiler for torch.compile, the Vulkan and GL libraries for the
# simulator later.
sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git tmux curl ca-certificates build-essential \
    libvulkan1 vulkan-tools libegl1 libgl1 libglib2.0-0 htop >/dev/null
echo "== packages installed"

if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
echo "== $("$HOME/.local/bin/uv" --version 2>/dev/null || uv --version)"
mkdir -p "$HOME/opi-job" "$HOME/.config/open-pi"
chmod 700 "$HOME/.config/open-pi"

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || echo "no GPU visible"
vk=$(vulkaninfo --summary 2>/dev/null | grep -i 'deviceName' | head -1 | sed 's/^ *//' || true)
echo "== Vulkan: ${vk:-no device listed}"
echo "== disks (the data needs about 120 GB, checkpoints about 60 GB more)"
df -h -x tmpfs -x devtmpfs -x overlay 2>/dev/null | awk 'NR==1 || $2 ~ /[0-9]T|[0-9]{3}G/'
free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 250 ]; then
    echo "WARNING: only $free_gb GB free under $HOME; start the job with --data <a folder on the large disk>"
fi
