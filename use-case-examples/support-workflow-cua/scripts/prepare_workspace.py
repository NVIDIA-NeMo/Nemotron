"""Download the pinned base model, install the NeMo Gym browser agent, and generate task splits."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RL = Path("/opt/nemo-rl")
MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
MODEL_REVISION = "fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe"

sys.path.insert(0, str(ROOT))
from gym_support.data import write_gym_dataset
from support_workflow.tasks import generate_tasks, write_dataset


def download_model() -> dict[str, str]:
    local_path = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        token=os.environ.get("HF_TOKEN"),
    )
    info = {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "local_path": str(Path(local_path).resolve()),
    }
    lock_path = ROOT / "artifacts/model-lock.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> None:
    os.chdir(ROOT)
    print(f"Downloading {MODEL_ID} ({MODEL_REVISION[:12]})...", flush=True)
    model = download_model()

    gym = RL / "3rdparty/Gym-workspace/Gym"
    agent = gym / "responses_api_agents/tutorial_support"
    agent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "gym_support/server.py", agent / "app.py")
    shutil.copy2(ROOT / "gym_support/requirements.txt", agent / "requirements.txt")
    for name, dest in (("gym_support/configs", "configs"), ("support_workflow", "support_workflow")):
        shutil.copytree(ROOT / name, agent / dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    actor = Path("/opt/ray_venvs/nemo_rl.environments.nemo_gym.NemoGym/bin/python")
    subprocess.run([actor, ROOT / "scripts/prepare_gym_envs.py"], cwd=gym, check=True)

    data_dir = ROOT / "data"
    if not (data_dir / "train.jsonl").is_file() or not (data_dir / "train.gym.jsonl").is_file():
        write_dataset(data_dir)
        write_gym_dataset(generate_tasks(), data_dir)

    print(f"Workspace ready (model={model['local_path']}). Open nemotron_super_vl_brev.ipynb in JupyterLab.")


if __name__ == "__main__":
    main()
