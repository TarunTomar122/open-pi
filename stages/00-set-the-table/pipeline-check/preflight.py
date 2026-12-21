"""Check that a GPU machine can run the pipeline check, and fail with a clear message if not.

Checks, in order: the GPU is visible to PyTorch with enough memory; the Vulkan loader and an
NVIDIA Vulkan driver file (ICD) are present; a C compiler and Python's headers exist (torch.compile
needs both); and the original SimplerEnv can draw one frame of the task headless, with the gripper
pose in its observation (the fork's addition). Saves the frame as a PNG and a small JSON record.

Run with the pipeline-check venv's Python, from anywhere:
    python preflight.py --task widowx_carrot_on_plate --out DIR [--no-compile]
"""

import argparse
import ctypes
import glob
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

ICD_DIRS = ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d"]


def fail(msg: str) -> None:
    print(f"[preflight] FAIL: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"[preflight] ok: {msg}", flush=True)


def check_gpu(record: dict, min_gb: float = 16) -> None:
    import torch

    if not torch.cuda.is_available():
        fail("PyTorch sees no GPU. Run this inside a GPU job.")
    props = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory / 1e9
    record["gpu_memory_gb"] = round(mem_gb)
    record["torch"] = torch.__version__
    record["torch_cuda"] = torch.version.cuda
    try:
        record["nvidia_driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.split("\n")[0].strip()
    except (OSError, subprocess.CalledProcessError):
        record["nvidia_driver"] = None
    # The name goes to the job log only, not into the saved record.
    print(f"[preflight] GPU 0: {props.name}, {mem_gb:.1f} GB, driver {record['nvidia_driver']}")
    if mem_gb < min_gb:
        fail(f"GPU has {mem_gb:.1f} GB, under {min_gb:g} GB; the reference model needs 13.6 GB in fp32 "
             "plus the simulator. Use a 48 GB card.")
    ok("GPU visible with enough memory")


def check_vulkan(record: dict, home: Path) -> None:
    try:
        ctypes.CDLL("libvulkan.so.1")
    except OSError:
        fail(
            "the Vulkan loader libvulkan.so.1 is missing. SAPIEN needs it to draw images. Without "
            "root, install conda-forge's 'libvulkan-loader' into a user folder and add its lib/ "
            "folder to LD_LIBRARY_PATH."
        )
    ok("Vulkan loader libvulkan.so.1 found")

    env_icd = os.environ.get("VK_ICD_FILENAMES")
    system_icds = [p for d in ICD_DIRS for p in sorted(glob.glob(f"{d}/nvidia*.json"))]
    if env_icd:
        missing = [p for p in env_icd.split(":") if not os.path.isfile(p)]
        if missing:
            fail(f"VK_ICD_FILENAMES names missing files: {missing}")
        record["vulkan_icd"] = "VK_ICD_FILENAMES"
        ok(f"Vulkan driver file from VK_ICD_FILENAMES: {env_icd}")
    elif system_icds:
        record["vulkan_icd"] = "system"
        ok(f"Vulkan driver file: {system_icds[0]}")
    else:
        # No ICD file. The NVIDIA driver library still provides Vulkan; write the file ourselves.
        try:
            ctypes.CDLL("libGLX_nvidia.so.0")
        except OSError:
            fail(
                "no NVIDIA Vulkan driver file (ICD) in "
                + ", ".join(ICD_DIRS)
                + " and libGLX_nvidia.so.0 cannot be loaded, so one cannot be written. Ask the "
                "admins whether the GPU nodes have the NVIDIA Vulkan driver installed."
            )
        icd = home / "vulkan" / "nvidia_icd.json"
        icd.parent.mkdir(parents=True, exist_ok=True)
        icd.write_text(json.dumps(
            {"file_format_version": "1.0.0",
             "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.2.155"}}, indent=2))
        os.environ["VK_ICD_FILENAMES"] = str(icd)
        record["vulkan_icd"] = "written"
        ok(f"no system Vulkan driver file; wrote {icd} (env.sh uses it from now on)")


def check_compiler(record: dict, compile_on: bool) -> None:
    cc = shutil.which("gcc") or shutil.which("cc")
    header = Path(sysconfig.get_paths()["include"]) / "Python.h"
    record["c_compiler"] = bool(cc)
    record["python_h"] = header.exists()
    if not compile_on:
        print("[preflight] note: torch.compile is off, compiler not tested")
        return
    # Compile and run a tiny function on the GPU: this exercises the C compiler, Python.h, the
    # libcuda lookup and Triton, which is everything torch.compile needs.
    import torch

    t0 = time.time()
    try:
        f = torch.compile(lambda x: torch.sin(x) * 2.0 + 1.0)
        y = f(torch.ones(1024, device="cuda"))
        torch.cuda.synchronize()
        assert abs(float(y[0]) - (2.0 * float(torch.sin(torch.tensor(1.0))) + 1.0)) < 1e-4
    except Exception as e:  # noqa: BLE001 - report any compile failure the same way
        fail(
            f"torch.compile does not work here ({type(e).__name__}: {str(e)[:300]}). C compiler: "
            f"{cc}; Python.h: {header.exists()}. If Triton cannot find libcuda.so, set "
            "TRITON_LIBCUDA_PATH to the folder holding it. The published run used torch.compile; "
            "use --no-compile only if this cannot be fixed, and report the deviation."
        )
    record["compile_test_seconds"] = round(time.time() - t0, 1)
    ok(f"torch.compile works on the GPU ({record['compile_test_seconds']} s)")


def check_render(record: dict, task: str, out: Path) -> None:
    import numpy as np
    import sapien.core as sapien
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    from importlib.metadata import version
    record["sapien"] = version("sapien")
    record["numpy"] = np.__version__
    t0 = time.time()
    env = simpler_env.make(task)
    obs, info = env.reset(options={"obj_init_options": {"episode_id": 0}})
    obs, *_ = env.step(np.zeros(7))
    image = get_image_from_maniskill2_obs_dict(env, obs)
    eef = obs.get("agent", {}).get("eef_pos")
    max_steps = env.spec.max_episode_steps
    instruction = env.get_language_instruction()
    env.close()
    record["render_seconds"] = round(time.time() - t0, 1)

    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        fail(f"rendered image has shape {image.shape} and dtype {image.dtype}, expected (480, 640, 3) uint8")
    if float(image.std()) < 5.0:
        fail(f"rendered image is nearly blank (std {image.std():.2f}); Vulkan is not drawing")
    if eef is None or np.asarray(eef).shape != (8,):
        fail("observation has no agent/eef_pos of length 8; this is not the author's SimplerEnv fork")
    import imageio

    png = out / f"preflight_{task}.png"
    imageio.imwrite(png, image)
    record.update(task=task, max_episode_steps=max_steps, instruction=instruction,
                  frame=png.name, image_std=round(float(image.std()), 1))
    ok(f"rendered {task} ('{instruction}', {max_steps} steps) to {png}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="widowx_carrot_on_plate")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-compile", action="store_true", help="torch.compile will be off")
    ap.add_argument("--min-gb", type=float, default=16,
                    help="smallest card accepted (16 for the reference model; less for a policy served elsewhere)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    home = Path(os.environ.get("OPI_PC_HOME", Path.home() / "open-pi-envs" / "openpizero"))

    record = {"python": sys.version.split()[0]}
    check_gpu(record, args.min_gb)
    check_vulkan(record, home)
    check_compiler(record, compile_on=not args.no_compile)
    check_render(record, args.task, args.out)
    (args.out / f"preflight_{args.task}.json").write_text(json.dumps(record, indent=2) + "\n")
    ok("all checks passed")


if __name__ == "__main__":
    main()
