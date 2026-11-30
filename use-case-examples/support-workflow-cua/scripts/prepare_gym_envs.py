"""Install tutorial Gym components before GPU workers enter the server-readiness deadline."""
import os
import subprocess
from pathlib import Path

from nemo_gym.config.global_config import GlobalConfigDictParserConfig, get_global_config_dict
from nemo_gym.server_runtime.supervisor.server_venv import get_venv_path, setup_env_command
from omegaconf import OmegaConf


def main():
    # Run inside the same pinned Ray actor environment as the Gym head server.
    # Offline config resolution derives package constraints without allocating ports.
    cache = Path(subprocess.check_output(["uv", "--color", "never", "cache", "dir"], text=True).strip())
    if not cache.is_absolute():
        raise RuntimeError(f"uv returned a relative cache directory: {cache!r}")
    config = get_global_config_dict(GlobalConfigDictParserConfig(
        initial_global_config_dict=OmegaConf.merge(
            GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
            {"skip_venv_if_present": True, "uv_venv_dir": os.environ["NEMO_GYM_VENV_DIR"],
             "uv_cache_dir": str(cache)},
        ),
        skip_load_from_cli=True, skip_load_from_dotenv=True, offline=True,
    ))
    env = {**os.environ, "UV_CACHE_DIR": config.uv_cache_dir}
    if config.uv_lock_timeout_seconds is not None:
        env["UV_LOCK_TIMEOUT"] = str(config.uv_lock_timeout_seconds)
    for component in ("environment_servers/legacy_agent", "responses_api_agents/tutorial_support",
                      "responses_api_models/vllm_model"):
        directory = Path.cwd() / component
        print(f"Preparing {component}", flush=True)
        subprocess.run(["bash", "-c", setup_env_command(directory, config, directory.name)],
                       cwd=directory, env=env, timeout=1800, check=True)
        python = get_venv_path(directory, config) / "bin/python"
        subprocess.run([str(python), "-c", "import nemo_gym, openai, fastapi"], cwd=directory, check=True)
        print(f"Ready {component}", flush=True)


if __name__ == "__main__":
    main()
