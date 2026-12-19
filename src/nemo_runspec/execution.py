# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Execution utilities for recipe commands.

Provides the shared building blocks for running recipes: startup commands,
environment variable setup, executor creation, git repo cloning, and local
subprocess execution.

Supported executor types:
- local: LocalExecutor for single-machine runs
- docker: DockerExecutor for containerized local runs
- slurm: SlurmExecutor for HPC clusters via SSH tunnel
- dgxcloud: DGXCloudExecutor for NVIDIA DGX Cloud (run:ai API)
- lepton: LeptonExecutor for NVIDIA DGX Cloud Lepton clusters

Design principle: extract only utilities, keep policy visible.
Commands should show exactly how they build executors and run experiments.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from nemo_runspec import data_mover

console = Console()
_log = logging.getLogger(__name__)


# =============================================================================
# Startup Commands
# =============================================================================


def get_startup_commands(env_config: dict | None) -> list[str]:
    """Extract and validate startup_commands from env config.

    Args:
        env_config: Environment configuration dict from run.env

    Returns:
        List of shell commands to run before training, or empty list
    """
    if not env_config:
        return []
    commands = env_config.get("startup_commands")
    if not commands:
        return []
    commands = _to_plain(commands)
    if not isinstance(commands, list):
        typer.echo(
            f"Error: startup_commands must be a list, got {type(commands).__name__}",
            err=True,
        )
        raise typer.Exit(1)
    for cmd in commands:
        if not isinstance(cmd, str):
            typer.echo(
                f"Error: startup_commands must be a list of strings, got {type(cmd).__name__}",
                err=True,
            )
            raise typer.Exit(1)
    return commands


def prepend_startup_to_cmd(startup_commands: list[str], cmd: str) -> str:
    """Prepend startup commands to a shell command string.

    Args:
        startup_commands: List of shell commands to run first
        cmd: The main command to run after startup

    Returns:
        Combined command string with startup commands prepended
    """
    if not startup_commands:
        return cmd
    # Join with && for fail-fast behavior
    startup_block = " && ".join(startup_commands)
    return f"{{ {startup_block}; }} && {cmd}"


def run_startup_commands_local(startup_commands: list[str]) -> None:
    """Run startup commands locally before training.

    Args:
        startup_commands: List of shell commands to run

    Raises:
        typer.Exit: If any command fails
    """
    for cmd in startup_commands:
        typer.echo(f"[startup] {cmd}")
        result = subprocess.run(cmd, shell=True, executable="/bin/bash")
        if result.returncode != 0:
            typer.echo(f"Error: startup command failed with code {result.returncode}", err=True)
            raise typer.Exit(result.returncode)


# =============================================================================
# Environment Variables
# =============================================================================


def _job_uses_wandb(job_config: Any) -> bool:
    """Whether this job actually needs W&B credentials.

    W&B artifact resolution needs ``run.wandb.project``, and W&B export needs an
    ``export.wandb`` section or ``wandb`` in ``execution.auto_export`` -- so a
    config with none of these cannot use W&B for anything. An explicitly
    exported ``WANDB_API_KEY`` counts as the operator opting in by hand.
    """
    from omegaconf import OmegaConf

    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        cfg = OmegaConf.to_container(job_config, resolve=False) if hasattr(job_config, "_content") else job_config
        if not isinstance(cfg, dict):
            return False
    except Exception:  # noqa: BLE001 - an unresolvable config must not block submission
        return False

    wandb_cfg = (cfg.get("run") or {}).get("wandb")
    if isinstance(wandb_cfg, dict) and (wandb_cfg.get("project") or wandb_cfg.get("entity")):
        return True
    if (cfg.get("export") or {}).get("wandb") is not None:
        return True
    destinations = ((cfg.get("execution") or {}).get("auto_export") or {}).get("destinations") or []
    return "wandb" in destinations


def _detect_wandb_api_key(env_vars: dict[str, str]) -> str | None:
    """Find and validate the ambient W&B key, writing it into ``env_vars``.

    The key is never bound to a local of its own. A frame local holding a
    credential is rendered into the traceback of anything that escapes this
    function, and the auth check below exists precisely to raise. It lives in
    ``env_vars`` instead, which is the payload it was always destined for.
    """
    try:
        import wandb

        if not wandb.api.api_key:
            return None
        env_vars["WANDB_API_KEY"] = wandb.api.api_key
        # Quick auth check — this is what the container will do later.
        _ = wandb.Api(timeout=10).viewer
    except Exception as e:
        err_str = str(e)
        err_type = type(e).__name__
        # wandb raises AuthenticationError for an unreachable server too, and
        # re-logging in cannot fix a network fault.
        unreachable = any(m in err_str.lower() for m in ("unable to connect", "connection refused", "timed out"))
        if not unreachable and ("401" in err_str or "Unauthorized" in err_str or "AuthenticationError" in err_type):
            raise RuntimeError(
                "WANDB_API_KEY is set but authentication failed (401 Unauthorized). "
                "Artifact resolution will fail inside the container. "
                "Fix: run 'wandb login --relogin' to refresh your credentials."
            ) from e
        # For non-auth errors (network timeout, etc.), still pass the key through:
        # it is already in env_vars above.
    return env_vars.get("WANDB_API_KEY")


def build_env_vars(job_config: Any, env_config: dict | None = None) -> dict[str, str]:
    """Build environment variables for nemo-run execution.

    Sets up:
    - NEMO_RUN_DIR for output paths
    - HF_HOME for HuggingFace cache (defaults to remote_job_dir/hf)
    - HF_TOKEN if logged in to HuggingFace
    - WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT if logged in to W&B

    Args:
        job_config: Full job configuration (contains run.wandb section)
        env_config: Environment configuration from env.toml (contains remote_job_dir)

    Returns:
        Dictionary of environment variables
    """
    from omegaconf import OmegaConf

    env_vars: dict[str, str] = {}

    # Set NEMO_RUN_DIR to remote_job_dir for shared filesystem operations
    # (e.g., artifact marker files for multi-node sync).
    # NOTE: This is the root job dir, NOT the exact /nemo_run mount source.
    # For resolving /nemo_run paths to Lustre, _resolve_to_lustre_path()
    # prefers /proc/mounts which gives the exact bind mount source.
    if env_config and env_config.get("remote_job_dir"):
        env_vars["NEMO_RUN_DIR"] = env_config["remote_job_dir"]

    # Set HF_HOME to remote_job_dir/hf if not explicitly set by user
    # This ensures HuggingFace downloads go to Lustre storage with sufficient space
    if os.environ.get("HF_HOME"):
        # Respect user's explicit HF_HOME setting
        env_vars["HF_HOME"] = os.environ["HF_HOME"]
    elif env_config and env_config.get("remote_job_dir"):
        env_vars["HF_HOME"] = f"{env_config['remote_job_dir']}/hf"

    # Auto-detect HuggingFace token. ``HfFolder.get_token`` was removed
    # in huggingface_hub 1.x; the modern ``get_token`` helper checks the
    # ``HF_TOKEN`` env var first, then ``$HF_HOME/token`` (or the legacy
    # ``~/.cache/huggingface/token`` path), so it works for both
    # `huggingface-cli login`-style and env-var-style auth setups.
    try:
        from huggingface_hub import get_token

        token = get_token()
        if token:
            env_vars["HF_TOKEN"] = token
    except Exception:
        pass

    # Auto-detect Weights & Biases API key and validate it before forwarding.
    # Validating early avoids wasting time on Slurm allocation + container import
    # only to fail with a 401 inside the container.
    #
    # Only for jobs that actually use W&B. This block otherwise made a stale
    # `wandb login` on the submitting host abort steps that never asked for W&B
    # -- an eval against a hosted endpoint would fail at submission with a 401
    # about artifact resolution it does not perform. It also skips a network
    # round-trip on every submission, and stops forwarding a credential to
    # containers that have no use for it.
    if _job_uses_wandb(job_config):
        _detect_wandb_api_key(env_vars)

    # Extract W&B entity and project from job config
    try:
        if hasattr(job_config, "run") and hasattr(job_config.run, "wandb"):
            wandb_config = OmegaConf.to_container(job_config.run.wandb, resolve=True)
            if wandb_config.get("entity"):
                env_vars["WANDB_ENTITY"] = str(wandb_config["entity"])
            if wandb_config.get("project"):
                env_vars["WANDB_PROJECT"] = str(wandb_config["project"])
                env_vars["WANDB_ENABLED"] = "true"
            if wandb_config.get("run_name") or wandb_config.get("name"):
                env_vars["WANDB_NAME"] = str(wandb_config.get("run_name") or wandb_config.get("name"))
            if wandb_config.get("group"):
                env_vars["WANDB_GROUP"] = str(wandb_config["group"])
            if wandb_config.get("job_type"):
                env_vars["WANDB_JOB_TYPE"] = str(wandb_config["job_type"])
            if wandb_config.get("tags"):
                env_vars["WANDB_TAGS"] = ",".join(str(tag) for tag in wandb_config["tags"])
    except Exception as e:
        _log.debug("Skipping W&B env extraction from job_config: %s", e)

    if "WANDB_PROJECT" in env_vars and hasattr(job_config, "run") and hasattr(job_config.run, "recipe"):
        try:
            recipe_name = str(job_config.run.recipe.name)
            env_vars.setdefault("WANDB_JOB_TYPE", recipe_name)
            env_vars.setdefault("WANDB_NAME", recipe_name.replace("/", "-"))
        except Exception as e:
            _log.debug("Skipping W&B recipe-name defaults: %s", e)

    # Merge explicit env_vars from run.env config (YAML or env.toml).
    # These are applied last so they can override auto-detected values above.
    if env_config:
        extra = env_config.get("env_vars") if hasattr(env_config, "get") else getattr(env_config, "env_vars", None)
        if extra and hasattr(extra, "items"):
            env_vars.update({str(k): str(v) for k, v in extra.items()})

    return env_vars


# =============================================================================
# Git Repo Cloning
# =============================================================================


def clone_git_repos_via_tunnel(tunnel: Any, remote_job_dir: str) -> list[str]:
    """Clone git repos on the remote side via SSH tunnel.

    This runs during executor setup, before job submission. The cloned repos
    are then mounted into the container.

    Args:
        tunnel: Connected SSH tunnel
        remote_job_dir: Remote directory for git cache

    Returns:
        List of container mount strings (e.g., "/path/to/repo:/opt/Target")
    """
    from nemo_runspec.config.resolvers import get_git_mounts

    git_mounts = get_git_mounts()
    if not git_mounts:
        return []

    cache_dir = f"{remote_job_dir}/git-cache"
    mounts = []

    # Ensure cache directory exists
    tunnel.run(f"mkdir -p {cache_dir}", hide=True)

    for repo_name, repo_info in git_mounts.items():
        url = repo_info["url"]
        ref = repo_info["ref"]
        target = repo_info.get("target", "")

        repo_cache = f"{cache_dir}/{repo_name}"

        # Clone or update the repo
        typer.echo(f"[auto_mount] Syncing {repo_name}@{ref}...")

        # Check if repo already exists
        result = tunnel.run(f"test -d {repo_cache}/.git && echo exists", hide=True, warn=True)

        # Check if ref is a full commit SHA (40 hex chars) - these are immutable
        is_commit_sha = len(ref) == 40 and all(c in "0123456789abcdef" for c in ref.lower())

        if result.ok and "exists" in result.stdout:
            # Repo exists in cache
            if is_commit_sha:
                # For exact commits, check if we already have it
                have_commit = tunnel.run(f"git -C {repo_cache} cat-file -t {ref} 2>/dev/null", hide=True, warn=True)
                if have_commit.ok:
                    typer.echo(f"[auto_mount] Using cached {repo_name}@{ref[:8]}...")
                else:
                    # Need to fetch to get this commit
                    typer.echo(f"[auto_mount] Fetching {repo_name} to get commit {ref[:8]}...")
                    tunnel.run(f"git -C {repo_cache} fetch origin", hide=True, warn=True)
            else:
                # For branches/tags, always fetch to get latest
                typer.echo(f"[auto_mount] Updating {repo_name}@{ref}...")
                fetch_result = tunnel.run(f"git -C {repo_cache} fetch origin", hide=True, warn=True)
                if not fetch_result.ok:
                    typer.echo("[auto_mount] Warning: fetch failed, will re-clone")
                    tunnel.run(f"rm -rf {repo_cache}", hide=True)
                    # Fall through to clone

        # Check again if we need to clone (either didn't exist or was removed)
        result = tunnel.run(f"test -d {repo_cache}/.git && echo exists", hide=True, warn=True)
        if not (result.ok and "exists" in result.stdout):
            # Fresh clone
            typer.echo(f"[auto_mount] Cloning {repo_name}...")
            clone_result = tunnel.run(f"git clone {url} {repo_cache}", hide=False, warn=True)
            if not clone_result.ok:
                typer.echo(f"Error: git clone failed for {repo_name}", err=True)
                raise typer.Exit(1)

        # Checkout the specific ref
        # For branches, use origin/{ref} to get latest remote version
        # For tags/commits, fall back to just {ref}
        checkout_result = tunnel.run(
            f"git -C {repo_cache} checkout origin/{ref} 2>/dev/null || git -C {repo_cache} checkout {ref}",
            hide=True,
            warn=True,
        )
        if not checkout_result.ok:
            typer.echo(f"Error: git checkout {ref} failed for {repo_name}", err=True)
            raise typer.Exit(1)

        # Reset to ensure clean state (discard any local changes)
        tunnel.run(f"git -C {repo_cache} reset --hard HEAD", hide=True, warn=True)

        typer.echo(f"[auto_mount] {repo_name} ready at {repo_cache}")

        # Add container mount if target specified
        if target:
            mounts.append(f"{repo_cache}:{target}")

    return mounts


# =============================================================================
# Container Auth Bridging (enroot → podman)
# =============================================================================


def _parse_netrc(content: str) -> dict[str, tuple[str, str]]:
    """Parse a netrc-style credentials file into ``{machine: (login, password)}``.

    Tolerant to extra whitespace and missing fields. Skips ``default``
    catch-all entries (along with their ``login`` / ``password`` tokens)
    since podman wants per-registry creds. Comments are not part of the
    netrc spec, so we don't strip ``#`` lines.
    """
    tokens = content.split()
    creds: dict[str, tuple[str, str]] = {}
    machine: str | None = None
    login: str | None = None
    password: str | None = None
    in_default_block = False
    i = 0

    def _flush() -> None:
        if machine and login is not None and password is not None:
            creds[machine] = (login, password)

    while i < len(tokens):
        tok = tokens[i]
        if tok == "machine":
            _flush()
            machine = tokens[i + 1] if i + 1 < len(tokens) else None
            login = password = None
            in_default_block = False
            i += 2
        elif tok == "default":
            # Flush any in-progress machine entry, then enter a swallow
            # state so the default block's login/password tokens don't
            # overwrite the previous machine's creds.
            _flush()
            machine = login = password = None
            in_default_block = True
            i += 1
        elif tok == "login" and i + 1 < len(tokens):
            if not in_default_block:
                login = tokens[i + 1]
            i += 2
        elif tok == "password" and i + 1 < len(tokens):
            if not in_default_block:
                password = tokens[i + 1]
            i += 2
        else:
            i += 1
    _flush()
    return creds


def materialize_podman_auth_from_enroot(
    tunnel: Any,
    out_dir: str,
    *,
    registries: Iterable[str] = ("nvcr.io",),
    enroot_credentials_path: str = "$HOME/.config/enroot/.credentials",
) -> str | None:
    """Translate enroot netrc credentials to a podman auth.json on the remote.

    Reads the enroot credentials file via the SSH tunnel, filters to
    entries for the requested registries, and writes a docker-format
    ``auth.json`` to ``<out_dir>/auth.json`` with mode ``0600``. The path
    is suitable for mounting into a podman build container at
    ``/root/.config/containers/auth.json`` (or ``$HOME/.docker/config.json``).

    Args:
        tunnel: A connected SSH tunnel exposing ``run(cmd, hide=, warn=)``.
        out_dir: Remote directory to write ``auth.json`` into. Created if
            missing. Should be on a path the user owns and that the
            container can read (typically the build cache dir).
        registries: Hostnames whose entries should be included in the
            generated auth.json. Defaults to ``("nvcr.io",)`` so other
            credentials in the netrc file are not exposed to the build.
        enroot_credentials_path: Override the source path. Default uses
            ``$HOME`` so the remote shell expands per user.

    Returns:
        Absolute remote path to the generated ``auth.json``, or ``None``
        when the credentials file is missing or contains no entries for
        the requested registries.

    Notes:
        Why this exists: enroot/pyxis pulls images using its own
        ``~/.config/enroot/.credentials`` file. When a recipe builds a
        container by running podman *inside* a pyxis-launched build
        container (e.g. ``nemotron omni3 build``), podman is a separate
        process with separate credential lookup paths and won't find the
        enroot creds. This helper bridges the two by translating the
        netrc-format credentials enroot already has into the docker
        config format podman expects, scoped to a configurable allowlist
        of registries to avoid leaking unrelated tokens.
    """
    quoted_path = enroot_credentials_path  # leave $HOME/quotes for remote shell
    cat_cmd = f'test -f "{quoted_path}" && cat "{quoted_path}" || true'
    result = tunnel.run(cat_cmd, hide=True, warn=True)
    content = (getattr(result, "stdout", "") or "").strip()
    if not content:
        return None

    creds = _parse_netrc(content)
    target_set = {r.lower() for r in registries}
    selected = {m: lp for m, lp in creds.items() if m.lower() in target_set}
    if not selected:
        return None

    auths = {
        machine: {
            "auth": base64.b64encode(f"{login}:{password}".encode()).decode(),
        }
        for machine, (login, password) in selected.items()
    }
    auth_json = json.dumps({"auths": auths})

    auth_path = f"{out_dir.rstrip('/')}/auth.json"
    encoded = base64.b64encode(auth_json.encode()).decode()
    write_cmd = (
        f"mkdir -p {shlex.quote(out_dir)} && "
        f"printf %s {shlex.quote(encoded)} | base64 -d > {shlex.quote(auth_path)} && "
        f"chmod 600 {shlex.quote(auth_path)}"
    )
    tunnel.run(write_cmd, hide=True)
    return auth_path


# =============================================================================
# Executor Creation
# =============================================================================


def _to_plain(value: Any) -> Any:
    """Convert OmegaConf containers to plain Python dicts/lists.

    nemo-run's serialization (fiddle) cannot handle OmegaConf DictConfig
    objects. This function recursively converts them so env.toml values
    like pvcs, mounts, and custom_spec work transparently.
    """
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except ImportError:
        pass
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def _get_env(env: Any, key: str, default: Any = None) -> Any:
    """Get value from env config (OmegaConf or dict).

    Args:
        env: OmegaConf DictConfig or dict
        key: Key to look up
        default: Default value if key not found

    Returns:
        Value or default
    """
    if env is None:
        return default
    # Works for both OmegaConf and dict
    return env.get(key, default) if hasattr(env, "get") else getattr(env, key, default)


def get_executor_type(env: Any, default: str = "slurm") -> str:
    """Return the ``executor`` key from env config, defaulting to ``slurm``.

    Shared helper so CLI commands don't each reimplement the OmegaConf/dict
    lookup for deciding which execution backend to dispatch to.
    """
    return _get_env(env, "executor", default)


def _resolve_container_image(env: Any, default_image: str | None) -> str | None:
    """Three-way container-image fallback shared by slurm/lepton/dgxcloud.

    Priority: ``env.container_image`` > ``env.container`` (legacy name) >
    caller-provided default (typically ``SPEC.image``).
    """
    return _get_env(env, "container_image") or _get_env(env, "container") or default_image


def _resolve_nodes_gpus(env: Any, script_resources: Any | None) -> tuple[int, int | None]:
    """Defaults for ``nodes`` / ``gpus_per_node`` — env.toml overrides the
    script's ``[tool.runspec.resources]`` which overrides 1/None."""
    default_nodes = script_resources.nodes if script_resources else 1
    default_gpus = script_resources.gpus_per_node if script_resources else None
    return (
        _get_env(env, "nodes", default_nodes),
        _get_env(env, "gpus_per_node", default_gpus),
    )


def create_executor(
    env: Any,
    env_vars: dict[str, str],
    packager: Any,
    *,
    attached: bool = False,
    force_squash: bool = False,
    default_image: str | None = None,
    script_resources: Any | None = None,
) -> Any:
    """Create a nemo-run executor based on env config.

    This handles the common pattern of building LocalExecutor or SlurmExecutor.
    For Ray executors, see the RL command implementation.

    Args:
        env: Environment configuration (OmegaConf DictConfig from parse_env, or dict)
        env_vars: Environment variables to pass to executor
        packager: Packager object (e.g., SelfContainedPackager)
        attached: Whether running in attached (--run) vs batch (--batch) mode
        force_squash: Force re-squash of container image
        default_image: Fallback container image (e.g., from SPEC.image) if env
            config doesn't specify one
        script_resources: RunspecResources from the script's [tool.runspec.resources].
            Used as defaults when env config doesn't specify nodes/gpus.

    Returns:
        Configured executor (LocalExecutor or SlurmExecutor)
    """
    executor_type = _get_env(env, "executor", "local")
    if executor_type == "local":
        return _create_local_executor(env, env_vars)
    if executor_type == "docker":
        return _create_docker_executor(env, env_vars, packager, default_image, script_resources)
    if executor_type == "slurm":
        return create_slurm_executor(
            env,
            env_vars,
            packager,
            default_image=default_image,
            script_resources=script_resources,
            attached=attached,
            force_squash=force_squash,
        )
    if executor_type == "dgxcloud":
        return _create_dgxcloud_executor(env, env_vars, packager, default_image, script_resources)
    if executor_type == "lepton":
        return _create_lepton_executor(env, env_vars, packager, default_image, script_resources)
    raise ValueError(f"Unknown executor type: {executor_type!r}. Supported: local, docker, slurm, dgxcloud, lepton")


# =============================================================================
# Local / Docker Executors
# =============================================================================


def _create_local_executor(env: Any, env_vars: dict[str, str]) -> Any:
    """LocalExecutor for single-machine runs (torchrun-based)."""
    import nemo_run as run

    return run.LocalExecutor(
        ntasks_per_node=_get_env(env, "nproc_per_node", 1),
        launcher="torchrun",
        env_vars=env_vars,
    )


def resolve_docker_mounts(mounts: Iterable[str]) -> list[str]:
    """Resolve host paths and omit mounts with unset environment variables."""
    resolved_mounts: list[str] = []
    for mount in mounts:
        if ":" not in mount:
            resolved_mounts.append(mount)
            continue
        host_path, container_path = mount.split(":", 1)
        expanded = os.path.expandvars(host_path)
        if "$" in expanded:
            typer.echo(
                f"[warning] Skipping mount {mount!r}: environment variable not set",
                err=True,
            )
            continue
        host_path = str(Path(expanded).expanduser())
        if not host_path.startswith("/"):
            host_path = str(Path.cwd() / host_path)
        resolved_mounts.append(f"{host_path}:{container_path}")

    return resolved_mounts


def _create_docker_executor(
    env: Any,
    env_vars: dict[str, str],
    packager: Any,
    default_image: str | None,
    script_resources: Any | None = None,
) -> Any:
    """DockerExecutor with env-var-expanded, path-resolved host mounts."""
    import nemo_run as run

    container_image = _resolve_container_image(env, default_image)
    if not container_image:
        raise ValueError("container_image required for docker executor")

    resolved_mounts = resolve_docker_mounts(_get_env(env, "mounts") or [])

    num_gpus = _get_env(env, "gpus_per_node")
    if num_gpus is None:
        num_gpus = _get_env(env, "nproc_per_node")
    if num_gpus is None and script_resources is not None:
        num_gpus = script_resources.gpus_per_node
    if num_gpus == "gpu":
        # Runspecs use "gpu" for all GPUs; Docker's DeviceRequest uses -1.
        num_gpus = -1

    # NeMo-Run pipes commands through tee. Bash must retain the command's
    # failure status rather than reporting tee's successful exit.
    env_vars = dict(env_vars)
    env_vars.setdefault("USER", os.environ.get("USER") or "nemotron")
    options = env_vars.get("SHELLOPTS", "").split(":")
    env_vars["SHELLOPTS"] = ":".join(dict.fromkeys([opt for opt in options if opt] + ["pipefail"]))
    return run.DockerExecutor(
        container_image=container_image,
        num_gpus=num_gpus,
        runtime=_get_env(env, "runtime", "nvidia"),
        ipc_mode=_get_env(env, "ipc_mode"),
        shm_size=_get_env(env, "shm_size"),
        volumes=resolved_mounts,
        additional_kwargs=_to_plain(_get_env(env, "additional_kwargs", {})),
        env_vars=env_vars,
        packager=packager,
    )


# =============================================================================
# Slurm Executor
# =============================================================================

_SENSITIVE_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")


def _is_sensitive_env_name(name: str) -> bool:
    """Return whether an environment variable name is likely to contain a secret."""
    upper_name = name.upper()
    return any(marker in upper_name for marker in _SENSITIVE_ENV_MARKERS)


def _slurm_secret_cleanup_setup(remote_path: str) -> str:
    """Build shell setup that sources a private env file without shell tracing."""
    quoted_path = shlex.quote(remote_path)
    return "\n".join(
        [
            f"_nemotron_secret_env_file={quoted_path}",
            "set +vx",
            'if ! . "$_nemotron_secret_env_file"; then',
            '    echo "Error: failed to load private Slurm environment" >&2',
            "    exit 1",
            "fi",
            "set -vx",
            'trap \'status=$?; if [ "$status" -eq 0 ] || '
            '[ "${SLURM_RESTART_COUNT:-0}" -ge "${TORCHX_MAX_RETRIES:-0}" ]; then '
            'rm -f "$_nemotron_secret_env_file"; fi\' EXIT',
        ]
    )


def _prepare_slurm_secret_env(
    env_vars: dict[str, str],
    *,
    tunnel: Any | None,
    remote_job_dir: str | None,
) -> tuple[dict[str, str], str | None]:
    """Move sensitive Slurm variables into a private, separately uploaded file.

    NeMo Run writes executor environment variables directly into generated
    configuration and sbatch files. Its Slurm template also enables shell
    verbose/xtrace output, so forwarding tokens there exposes them both at
    rest and in job logs. This helper keeps non-sensitive variables on the
    executor while uploading secrets to a mode-0600 file that the job sources
    with tracing disabled.
    """
    public_env = {key: value for key, value in env_vars.items() if not _is_sensitive_env_name(key)}
    secret_env = {key: value for key, value in env_vars.items() if _is_sensitive_env_name(key)}
    if not secret_env:
        return public_env, None
    if not remote_job_dir:
        raise ValueError("remote_job_dir is required to deliver Slurm secrets securely")

    secret_dir = f"{str(remote_job_dir).rstrip('/')}/.nemotron-secrets"
    remote_path = f"{secret_dir}/{uuid.uuid4().hex}.env"
    payload = "".join(f"export {key}={shlex.quote(str(value))}\n" for key, value in secret_env.items())

    local_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="nemotron-slurm-env-",
            suffix=".env",
            delete=False,
        ) as secret_file:
            local_path = secret_file.name
            secret_file.write(payload)
        os.chmod(local_path, 0o600)

        if tunnel is not None:
            quoted_dir = shlex.quote(secret_dir)
            quoted_remote_path = shlex.quote(remote_path)
            tunnel.run(
                f"umask 077; mkdir -p {quoted_dir} && chmod 700 {quoted_dir} "
                f"&& : > {quoted_remote_path} && chmod 600 {quoted_remote_path}",
                hide=True,
            )
            tunnel.put(local_path, remote_path)
            tunnel.run(f"chmod 600 {quoted_remote_path}", hide=True)
        else:
            local_secret_dir = Path(secret_dir)
            local_secret_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(local_secret_dir, 0o700)
            shutil.copyfile(local_path, remote_path)
            os.chmod(remote_path, 0o600)
    finally:
        if local_path:
            Path(local_path).unlink(missing_ok=True)

    return public_env, _slurm_secret_cleanup_setup(remote_path)


def create_slurm_executor(
    env: Any,
    env_vars: dict[str, str],
    packager: Any,
    *,
    default_image: str | None = None,
    script_resources: Any | None = None,
    attached: bool = False,
    force_squash: bool = False,
    launcher: str | None = "torchrun",
) -> Any:
    """SlurmExecutor for HPC clusters via SSH tunnel.

    Handles SSH tunneling, container image squashing, git-repo mounting,
    partition selection (attached vs batch), and lustre / ray-temp mounts.

    Pass ``launcher=None`` for Ray-based flows (data prep, RL) that wrap the
    command themselves and don't want nemo-run to inject a torchrun prefix.
    """
    import nemo_run as run

    remote_job_dir = _get_env(env, "remote_job_dir")

    # SSH tunnel (optional). ``identity`` lets the user point paramiko at a
    # specific key when ssh-agent isn't running / no default key matches.
    tunnel = None
    if _get_env(env, "tunnel") == "ssh":
        tunnel_kwargs: dict[str, Any] = {
            "host": _get_env(env, "host", "localhost"),
            "user": _get_env(env, "user"),
            "job_dir": remote_job_dir,
        }
        identity = _get_env(env, "identity")
        if identity:
            tunnel_kwargs["identity"] = os.path.expanduser(str(identity))
        tunnel = run.SSHTunnel(**tunnel_kwargs)

    container_image = _resolve_container_image(env, default_image)

    # Force-resolve ``env.mounts`` BEFORE cloning: any ``${auto_mount:git+...}``
    # entries only register themselves in the global ``get_git_mounts()``
    # registry at resolution time, and ``clone_git_repos_via_tunnel`` reads
    # from that registry. Accessing the list here triggers OmegaConf to walk
    # and resolve each element. Cache the result so the later step reuses it.
    raw_mounts = list(_get_env(env, "mounts") or [])

    # One tunnel.connect() block covers both squashing and git-repo cloning.
    git_mounts: list[str] = []
    if tunnel and remote_job_dir:
        tunnel.connect()
        if container_image:
            from nemo_runspec.squash import ensure_squashed_image

            env_dict = dict(env) if env else {}
            container_image = ensure_squashed_image(
                tunnel, container_image, remote_job_dir, env_dict, force=force_squash
            )
        git_mounts = clone_git_repos_via_tunnel(tunnel, remote_job_dir)

    # Partition selection: attached (--run) vs batch (--batch) can route to
    # different Slurm queues, falling back to a single shared ``partition``.
    partition_key = "run_partition" if attached else "batch_partition"
    partition = _get_env(env, partition_key) or _get_env(env, "partition")

    # Container mounts = explicit mounts (minus auto-mount placeholders)
    # + git-cloned repos + optional /lustre + optional ray-temp dir.
    mounts = [m for m in raw_mounts if not m.startswith("__auto_mount__:")]
    mounts.extend(git_mounts)
    lustre_mount = _get_env(env, "lustre_mount", "/lustre:/lustre")
    if lustre_mount:
        mounts.append(lustre_mount)
    if remote_job_dir:
        ray_temp_path = f"{remote_job_dir}/ray_temp"
        mounts.append(f"{ray_temp_path}:/ray-cluster")
        if tunnel:
            tunnel.run(f"mkdir -p {ray_temp_path}", hide=True)

    nodes, gpus_per_node = _resolve_nodes_gpus(env, script_resources)
    public_env_vars, secret_setup_lines = _prepare_slurm_secret_env(
        env_vars,
        tunnel=tunnel,
        remote_job_dir=remote_job_dir,
    )
    setup_lines = _get_env(env, "setup_lines")
    checkpoint_dir = _get_env(env, "shared_checkpoint_dir")
    if checkpoint_dir:
        mounts.append(f"{checkpoint_dir}:{checkpoint_dir}")
        prepare_checkpoint = f"mkdir -p -m 700 -- {shlex.quote(str(checkpoint_dir))} || exit 1"
        setup_lines = "\n".join(line for line in (setup_lines, prepare_checkpoint) if line)
    if secret_setup_lines:
        setup_lines = "\n".join(
            line for line in (secret_setup_lines, str(setup_lines) if setup_lines else None) if line
        )

    executor_kwargs: dict[str, Any] = {
        "account": _get_env(env, "account"),
        "partition": partition,
        "nodes": nodes,
        "ntasks_per_node": _get_env(env, "ntasks_per_node", gpus_per_node or 1),
        "gpus_per_node": gpus_per_node,
        "cpus_per_task": _get_env(env, "cpus_per_task"),
        "time": _get_env(env, "time", "04:00:00"),
        "container_image": container_image,
        "container_mounts": mounts,
        "tunnel": tunnel,
        "packager": packager,
        "mem": _get_env(env, "mem"),
        "env_vars": public_env_vars,
        "launcher": launcher,
        "setup_lines": setup_lines,
    }
    if _get_env(env, "exclusive"):
        executor_kwargs["exclusive"] = True

    return run.SlurmExecutor(**executor_kwargs)


# =============================================================================
# DGX Cloud Executor
# =============================================================================


def _create_dgxcloud_executor(
    env: Any,
    env_vars: dict[str, str],
    packager: Any,
    default_image: str | None,
    script_resources: Any | None,
) -> Any:
    """Create a DGXCloudExecutor for NVIDIA DGX Cloud (run:ai).

    Required env.toml fields:
        base_url: DGX Cloud API base URL
        kube_apiserver_url: Run:ai Kubernetes API server URL
        client_id: OAuth client ID (or legacy app_id)
        client_secret: OAuth client secret (or legacy app_secret)
        project_name: DGX Cloud project name
        pvc_nemo_run_dir: PVC path for nemo-run job directory

    Optional fields:
        container_image, nodes, gpus_per_node, nprocs_per_node,
        pvcs (list of PVC mount dicts), distributed_framework,
        custom_spec (dict for additional workload spec overrides)
    """
    import nemo_run as run

    container_image = _resolve_container_image(env, default_image)
    if not container_image:
        raise ValueError("container_image required for dgxcloud executor")

    base_url = _get_env(env, "base_url")
    if not base_url:
        raise ValueError("base_url required for dgxcloud executor")

    kube_apiserver_url = _get_env(env, "kube_apiserver_url")
    if not kube_apiserver_url:
        raise ValueError("kube_apiserver_url required for dgxcloud executor")

    # Accept both old (app_id/app_secret) and new (client_id/client_secret)
    # names in env.toml. DGXCloudExecutor itself now requires client_id /
    # client_secret (post nemo-run PR #480 / 0.10rc).
    client_id = _get_env(env, "client_id") or _get_env(env, "app_id")
    client_secret = _get_env(env, "client_secret") or _get_env(env, "app_secret")
    if not client_id or not client_secret:
        raise ValueError("client_id/client_secret (or legacy app_id/app_secret) required for dgxcloud executor")

    project_name = _get_env(env, "project_name")
    if not project_name:
        raise ValueError("project_name required for dgxcloud executor")

    pvc_nemo_run_dir = _get_env(env, "pvc_nemo_run_dir")
    if not pvc_nemo_run_dir:
        raise ValueError("pvc_nemo_run_dir required for dgxcloud executor")

    nodes, gpus_per_node = _resolve_nodes_gpus(env, script_resources)
    executor_kwargs: dict[str, Any] = {
        "base_url": base_url,
        "kube_apiserver_url": kube_apiserver_url,
        "client_id": client_id,
        "client_secret": client_secret,
        "project_name": project_name,
        "container_image": container_image,
        "pvc_nemo_run_dir": pvc_nemo_run_dir,
        "nodes": nodes,
        "gpus_per_node": gpus_per_node or 0,
        "nprocs_per_node": _get_env(env, "nprocs_per_node") or _get_env(env, "ntasks_per_node", 1),
        "packager": packager,
        "env_vars": env_vars,
    }

    pvcs = _get_env(env, "pvcs")
    if pvcs:
        executor_kwargs["pvcs"] = _to_plain(pvcs)

    distributed_framework = _get_env(env, "distributed_framework")
    if distributed_framework:
        executor_kwargs["distributed_framework"] = distributed_framework

    custom_spec = _get_env(env, "custom_spec")
    if custom_spec:
        executor_kwargs["custom_spec"] = _to_plain(custom_spec)

    launcher = _get_env(env, "launcher", "torchrun")
    if launcher:
        executor_kwargs["launcher"] = launcher

    executor = run.DGXCloudExecutor(**executor_kwargs)
    # run:AI's Args field is hard-capped at 10 000 chars (HTTP 400 above).
    # nemo-run's fork defaults to 9500 for ~500 char headroom. Expose a knob
    # for advanced tuning but keep the safe default.
    max_args = _get_env(env, "dgxcloud_max_args_chars")
    if max_args is not None:
        executor.MAX_ARGS_CHARS = int(max_args)
    return executor


# =============================================================================
# Lepton Executor
# =============================================================================


def _create_lepton_executor(
    env: Any,
    env_vars: dict[str, str],
    packager: Any,
    default_image: str | None,
    script_resources: Any | None,
) -> Any:
    """Create a LeptonExecutor for NVIDIA DGX Cloud Lepton clusters.

    Required env.toml fields:
        nemo_run_dir: Remote directory for nemo-run job files on the Lepton cluster

    Optional fields:
        container_image, nodes, gpus_per_node, nprocs_per_node,
        resource_shape, node_group, node_reservation,
        shared_memory_size, mounts (list of mount dicts),
        image_pull_secrets, secret_vars (env var name -> Lepton secret name),
        custom_spec, pre_launch_commands
    """
    import nemo_run as run

    container_image = _resolve_container_image(env, default_image)
    if not container_image:
        raise ValueError("container_image required for lepton executor")

    nemo_run_dir = _get_env(env, "nemo_run_dir")
    if not nemo_run_dir:
        raise ValueError("nemo_run_dir required for lepton executor")

    nodes, gpus_per_node = _resolve_nodes_gpus(env, script_resources)
    executor_kwargs: dict[str, Any] = {
        "container_image": container_image,
        "nemo_run_dir": nemo_run_dir,
        "nodes": nodes,
        "gpus_per_node": gpus_per_node or 0,
        "nprocs_per_node": _get_env(env, "nprocs_per_node") or _get_env(env, "ntasks_per_node", 1),
        "packager": packager,
        "env_vars": env_vars,
    }

    resource_shape = _get_env(env, "resource_shape")
    if resource_shape:
        executor_kwargs["resource_shape"] = resource_shape

    node_group = _get_env(env, "node_group")
    if node_group:
        executor_kwargs["node_group"] = node_group

    node_reservation = _get_env(env, "node_reservation")
    if node_reservation:
        executor_kwargs["node_reservation"] = node_reservation

    shared_memory_size = _get_env(env, "shared_memory_size")
    if shared_memory_size is not None:
        executor_kwargs["shared_memory_size"] = int(shared_memory_size)

    mounts = _get_env(env, "mounts")
    if mounts:
        # Filter out __auto_mount__ strings (Slurm-specific, not valid on cloud)
        plain = _to_plain(mounts)
        executor_kwargs["mounts"] = [m for m in plain if not (isinstance(m, str) and m.startswith("__auto_mount__"))]

    image_pull_secrets = _get_env(env, "image_pull_secrets")
    if image_pull_secrets:
        executor_kwargs["image_pull_secrets"] = list(image_pull_secrets)

    # Map ENV_VAR_NAME -> Lepton secret name. Values are injected by the
    # platform via `valueFrom.secretNameRef`, so the token never appears in the
    # profile, the job spec, `lep job get`, or any log line -- unlike env_vars,
    # whose values are stored verbatim in the submitted spec.
    secret_vars = _get_env(env, "secret_vars")
    if secret_vars:
        secret_map = {str(k): str(v) for k, v in _to_plain(secret_vars).items()}
        executor_kwargs["secret_vars"] = secret_map
        # A name carried by secret_vars must not also be an env_var. build_env_vars
        # resolves HF_TOKEN and WANDB_API_KEY from the ambient environment, so
        # without this the spec would carry both the secret reference and the
        # value it was meant to replace -- which Lepton rejects as a duplicate
        # environment entry, and which would defeat the point if it did not.
        env_vars = executor_kwargs.get("env_vars")
        if isinstance(env_vars, dict):
            executor_kwargs["env_vars"] = {
                k: v for k, v in env_vars.items() if k not in secret_map
            }

    # LeptonRayCluster needs a plain version ("2.48.0"), not the default
    # image-tag string 'ray:2.48.0-py312-gpu' that nemo-run supplies.
    ray_version = _get_env(env, "ray_version")
    if ray_version:
        executor_kwargs["ray_version"] = ray_version

    custom_spec = _get_env(env, "custom_spec")
    if custom_spec:
        executor_kwargs["custom_spec"] = _to_plain(custom_spec)

    # Keep Lepton executor pre-launch user-controlled. auto_mount git repos are
    # cloned in the inline launch script so config decoding, source staging, and
    # repo setup happen in one predictable order.
    pre_launch = list(_get_env(env, "pre_launch_commands") or [])
    if pre_launch:
        executor_kwargs["pre_launch_commands"] = pre_launch

    launcher = _get_env(env, "launcher", "torchrun")
    if launcher:
        executor_kwargs["launcher"] = launcher

    return run.LeptonExecutor(**executor_kwargs)


# =============================================================================
# Cloud Execution (Lepton / DGX Cloud)
# =============================================================================


def _git_mount_commands() -> list[str]:
    """Convert registered auto_mount git repos to shell clone commands.

    On Slurm, auto_mount repos are cloned via SSH tunnel and bind-mounted
    into the container. On cloud executors (Lepton/DGXCloud), bind mounts
    aren't available, so we clone the repos inside the container instead.

    Returns:
        List of shell commands like:
          "rm -rf /opt/megatron-lm && git clone --depth 1 -b <ref> <url> /opt/megatron-lm"
    """
    from nemo_runspec.config.resolvers import get_git_mounts

    commands = []
    for repo_name, info in get_git_mounts().items():
        url = info["url"]
        ref = info.get("ref", "main")
        target = info.get("target", "")
        if not target:
            continue

        # Check if ref is a commit SHA (40 hex chars) vs branch/tag name.
        # git clone --depth 1 -b only works with branch/tag names.
        is_sha = len(ref) == 40 and all(c in "0123456789abcdef" for c in ref.lower())
        if is_sha:
            # For specific commits: try shallow fetch, but don't delete the
            # existing target if fetch fails (keeps container's built-in version).
            # GitHub often blocks fetching arbitrary SHAs with --depth 1.
            commands.append(
                f"(git init /tmp/_git_{repo_name} && git -C /tmp/_git_{repo_name} remote add origin {url}"
                f" && git -C /tmp/_git_{repo_name} fetch --depth 1 origin {ref}"
                f" && git -C /tmp/_git_{repo_name} checkout FETCH_HEAD"
                f" && rm -rf {target} && mv /tmp/_git_{repo_name} {target})"
                f" || echo '[auto_mount] WARNING: Could not fetch {ref[:12]}, using container built-in {target}'"
            )
        else:
            commands.append(f"rm -rf {target} && git clone --depth 1 -b {ref} {url} {target}")
    return commands


def _derive_cloud_workspace(env: Any) -> str:
    """Derive persistent storage root from env config.

    Priority: explicit ``workspace`` > first mount/PVC path > ``/tmp``.
    """
    explicit = _get_env(env, "workspace")
    if explicit:
        return explicit

    executor_type = _get_env(env, "executor", "")
    if executor_type == "lepton":
        mounts = _to_plain(_get_env(env, "mounts") or [])
        # Skip auto_mount strings — only real mount dicts have mount_path.
        for m in mounts:
            if isinstance(m, dict) and m.get("mount_path"):
                return m["mount_path"]
    else:
        pvcs = _to_plain(_get_env(env, "pvcs") or [])
        for p in pvcs:
            if isinstance(p, dict) and p.get("path"):
                return p["path"]

    import logging

    logging.getLogger(__name__).warning("No workspace, mounts, or pvcs configured — output goes to ephemeral /tmp")
    return "/tmp"


def _pip_extra_cmd(pkg: str) -> str:
    """Install one `pip_extras` package, loudly on failure.

    Kept non-fatal: some profiles list packages that are already present or
    unavailable in a given image, and hard-failing here would break pipelines
    that work today. But `-q ... 2>/dev/null || true` hid the failure entirely,
    so a missing dependency surfaced minutes later as a ModuleNotFoundError in
    a job whose logs were already gone. The marker below is greppable.
    """
    return (
        f"pip install -q {pkg} || "
        f'echo "[nemotron][pip_extras] FAILED to install {pkg} -- '
        f'a later ModuleNotFoundError for it starts here" >&2'
    )


def _transport_env_cleanup_cmd() -> str:
    """Mask one-shot source/config transport vars before spawning user code.

    NeMo-RL calls ``ray.init(runtime_env={"env_vars": dict(os.environ)})``.
    Keeping base64 source/config payloads in ``os.environ`` makes every Ray
    worker inherit large transient vars, which can kill worker startup on
    Lepton Ray clusters. The files have already been decoded by this point.

    Do not simply ``unset`` these keys. The RayCluster pods/raylets were
    created with the transport variables, so later workers inherit those base
    values unless the driver's runtime_env explicitly overrides them. Exporting
    empty values keeps the runtime_env tiny while masking the inherited payloads.
    """
    return (
        'if [ -n "${_NEMOTRON_SRC_CHUNKS:-}" ]; then '
        'i=0; while [ "$i" -lt "${_NEMOTRON_SRC_CHUNKS}" ]; do '
        'export "_NEMOTRON_SRC_CHUNK_${i}="; i=$((i+1)); '
        "done; export _NEMOTRON_SRC_CHUNKS=0; fi; "
        "export _NEMOTRON_SRC_SHA256= _NEMOTRON_CONFIG_B64="
    )


def _cloud_script_path(script_path: str, pod_src_root: str) -> str:
    """Return a script path that is valid inside a cloud pod.

    Cloud chunk transport extracts repo ``src/`` contents into a unique
    ``pod_src_root`` where ``nemotron/...`` sits at the root. The launcher also
    exposes that tree as pod-local ``/nemo_run/code/src`` for compatibility
    with configs that were normalized to ``/nemo_run/code``. Prefer that
    pod-local path for file-based ``{script}`` commands so concurrent jobs do
    not share a mutable ``${workspace}/_nemotron/src`` symlink.
    """
    if pod_src_root != "/nemo_run/code/src" and script_path.startswith("src/"):
        return f"/nemo_run/code/{script_path}"
    return script_path


def _cloud_config_path(nemotron_home: str, config_bytes: bytes) -> str:
    """Return a per-submission config path on shared cloud storage."""
    digest = hashlib.sha256(config_bytes).hexdigest()[:16]
    return f"{nemotron_home}/config-{digest}-{uuid.uuid4().hex[:8]}.yaml"


def _ray_node_source_sync_cmd(pod_src_root: str, ready_marker: str | None) -> str:
    """Return a shell command that ensures chunked source exists on every Ray node.

    Lepton's ``RayCluster`` currently ignores ``pre_ray_start_commands``. The
    head entrypoint can still run a tiny Ray task pinned once per live node,
    which covers both shared-PVC clusters (marker already visible, tasks skip)
    and node-local filesystems (workers extract their own copy).
    """
    if not ready_marker:
        return "true"

    code = f"""
import base64
import hashlib
import os

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

DEST = {pod_src_root!r}
MARKER = {ready_marker!r}

n = int(os.environ.get("_NEMOTRON_SRC_CHUNKS", "0"))
if n < 1:
    raise RuntimeError("_NEMOTRON_SRC_CHUNKS is missing; cannot sync source to Ray nodes")
payload = "".join(os.environ[f"_NEMOTRON_SRC_CHUNK_{{i}}"] for i in range(n))
raw = base64.b64decode(payload)
expected = os.environ.get("_NEMOTRON_SRC_SHA256")
if expected and hashlib.sha256(raw).hexdigest()[:16] != expected:
    raise RuntimeError("source payload digest mismatch")

ray.init(address="auto", ignore_reinit_error=True)


@ray.remote(num_cpus=0)
def _extract_on_node(raw_bytes, dest, marker):
    import copy
    import io
    import os
    import shutil
    import tarfile

    if marker and os.path.exists(marker):
        return "already-ready"
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    elif os.path.exists(dest):
        os.remove(dest)
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            _, _, stripped_name = member.name.partition("/")
            if not stripped_name:
                continue
            member = copy.copy(member)
            member.name = stripped_name
            tf.extract(member, dest)
    if marker:
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write("ready\\n")
    return "extracted"


node_ids = []
seen = set()
for node in ray.nodes():
    node_id = node.get("NodeID")
    if node.get("Alive") and node_id and node_id not in seen:
        node_ids.append(node_id)
        seen.add(node_id)
if not node_ids:
    raise RuntimeError("Ray reported no live nodes for source sync")

raw_ref = ray.put(raw)
refs = [
    _extract_on_node.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    ).remote(raw_ref, DEST, MARKER)
    for node_id in node_ids
]
ray.get(refs, timeout=600)
print(f"[stage] source ready on {{len(node_ids)}} Ray node(s)")
"""
    return f"python3 -c {shlex.quote(code)}"


def _pwd_symlink_cmd(nemotron_home: str, pod_src_root: str) -> str:
    """Expose staged source at ``$PWD/src`` for configs using ``${oc.env:PWD}``."""
    return (
        f"mkdir -p {nemotron_home}/src"
        f" && rm -rf {nemotron_home}/src/nemotron {nemotron_home}/src/nemo_runspec"
        f" && ln -sfn {pod_src_root}/nemotron {nemotron_home}/src/nemotron"
        f" && ln -sfn {pod_src_root}/nemo_runspec {nemotron_home}/src/nemo_runspec"
    )


def execute_cloud(
    script_path: str,
    train_path: Path,
    env: Any,
    env_vars: dict[str, str],
    passthrough: list[str],
    attached: bool,
    *,
    default_image: str | None = None,
    script_resources: Any | None = None,
    startup_commands: list[str] | None = None,
    run_command: str | None = None,
    setup_commands: list[str] | None = None,
    launch: str | None = None,
) -> None:
    """Execute a recipe script on Lepton or DGX Cloud.

    Source distribution is delegated to :mod:`nemo_runspec.data_mover`. For
    Lepton and DGX Cloud, the local ``src/`` subset is tarred, base64-encoded,
    split across ``_NEMOTRON_SRC_CHUNK_*`` environment variables, and decoded
    into a unique ``{workspace}/_nemotron/src-<digest>`` path inside the pod.
    This is airgap-friendly and picks up local uncommitted edits without
    relying on remote git clones.

    How it works:
    1. ``data_mover`` stages local source through executor-appropriate transport.
    2. Config YAML is passed as a base64 env var and decoded into the workspace.
    3. Extra packages from ``pip_extras`` are installed (CLI deps, etc.).
    4. ``PYTHONPATH`` points at the staged source root.
    5. ``PWD`` is set to ``{workspace}/_nemotron`` so configs using
       (``${oc.env:PWD}/../output/...``) land on persistent storage.
    """
    import base64

    import nemo_run as run

    executor_type = _get_env(env, "executor")

    # ── 1. Workspace & paths ─────────────────────────────────────────
    workspace = _derive_cloud_workspace(env)
    nemotron_home = f"{workspace}/_nemotron"
    config_bytes = train_path.read_bytes()
    config_path = _cloud_config_path(nemotron_home, config_bytes)

    # ── 2. Config + source transport ────────────────────────────────
    env_vars["_NEMOTRON_CONFIG_B64"] = base64.b64encode(config_bytes).decode("ascii")
    transport = data_mover.plan_for(
        executor_type=executor_type or "",
        env_vars=env_vars,
        script_path=script_path,
        pod_nemotron_home=nemotron_home,
        repo_root=_get_env(env, "repo_root"),
    )

    # ── 3. Executor ──────────────────────────────────────────────────
    if executor_type == "lepton":
        executor = _create_lepton_executor(env, env_vars, transport.packager, default_image, script_resources)
    else:
        executor = _create_dgxcloud_executor(env, env_vars, transport.packager, default_image, script_resources)
    # We wrap the final command ourselves; never let nemo-run inject a launcher.
    executor.launcher = None

    # ── 4. Config from env.toml ──────────────────────────────────────
    pip_extras = _to_plain(_get_env(env, "pip_extras") or [])

    # ── 5. Run command ───────────────────────────────────────────────
    module_path = script_path.replace("src/", "").replace("/", ".").removesuffix(".py")
    if launch == "torchrun":
        # Multi-process training. Lepton/DGXCloud populate NODE_RANK /
        # MASTER_ADDR / MASTER_PORT per worker pod.
        nnodes = _get_env(env, "nodes") or (script_resources.nodes if script_resources else 1)
        nproc = next(
            v
            for v in (
                _get_env(env, "nprocs_per_node"),
                _get_env(env, "ntasks_per_node"),
                _get_env(env, "gpus_per_node"),
                script_resources.gpus_per_node if script_resources else 1,
            )
            if v is not None
        )
        default_cmd = (
            f"torchrun --nnodes {nnodes} --nproc-per-node {nproc}"
            " --node-rank ${{NODE_RANK:-0}}"
            " --master-addr ${{MASTER_ADDR:-127.0.0.1}}"
            " --master-port ${{MASTER_PORT:-29500}}"
            f" -m {module_path} --config {{config}}"
        )
    else:
        default_cmd = f"python -m {module_path} --config {{config}}"
    effective_cmd = run_command or _get_env(env, "run_command") or default_cmd
    script_cmd = effective_cmd.format(
        script=_cloud_script_path(script_path, transport.pod_src_root),
        config=config_path,
    )
    if passthrough:
        script_cmd += " " + " ".join(passthrough)

    # ── 6. Inline launch script ──────────────────────────────────────
    parts: list[str] = [
        # Decode config to persistent workspace
        f"mkdir -p {nemotron_home}",
        f"echo $_NEMOTRON_CONFIG_B64 | base64 -d > {config_path}",
    ]
    # Per-transport extraction (env-var chunks, job_dir tarball, or nothing).
    parts.extend(transport.pre_script_cmds)
    if transport.pod_src_root != "/nemo_run/code/src":
        # Configs are normalized to /nemo_run/code/... before submission. The
        # cloud chunk transport stages source elsewhere, so keep that legacy
        # path valid for packaged data files referenced from YAML.
        parts.append(
            "mkdir -p /nemo_run/code && rm -rf /nemo_run/code/src && "
            f"ln -s {transport.pod_src_root} /nemo_run/code/src"
        )
    parts.append(_transport_env_cleanup_cmd())
    # Extra pip packages from env.toml (CLI deps, experimental libs, etc.)
    for pkg in pip_extras:
        parts.append(_pip_extra_cmd(pkg))
    # Clone auto_mount git repos (Megatron-LM, Megatron-Bridge, etc.)
    # On Slurm these are bind-mounted; on cloud we clone inside the container.
    parts.extend(_git_mount_commands())
    # Caller-provided setup & env.toml startup commands
    if setup_commands:
        parts.extend(setup_commands)
    if startup_commands:
        parts.extend(startup_commands)

    # Final line: activate source + run. PYTHONPATH points at the unique staged
    # tree; file-based ``{script}`` commands are rewritten to pod-local
    # ``/nemo_run/code/src`` above.
    launch_cmd = (
        f"export PYTHONPATH={transport.pod_src_root}:${{PYTHONPATH:-}}"
        f" && export RAY_RUNTIME_ENV_PYTHONPATH={transport.pod_src_root}"
    )
    if transport.needs_pwd_symlinks:
        launch_cmd += f" && {_pwd_symlink_cmd(nemotron_home, transport.pod_src_root)}"
    launch_cmd += f" && export PWD={nemotron_home} && cd {nemotron_home} && {script_cmd}"
    parts.append(launch_cmd)

    # ── 7. Submit ────────────────────────────────────────────────────
    script_task = run.Script(inline=" && ".join(parts))
    # Derive a short, RFC-1123-friendly job name from the script's tail.
    # Strip whichever marker prefix the script lives under (recipes/ for
    # recipe scripts or steps/ for generic step scripts) so the absolute
    # repo path doesn't leak into the slug.
    _path_tail = script_path
    for _marker in ("src/nemotron/recipes/", "src/nemotron/steps/"):
        if _marker in _path_tail:
            _path_tail = _path_tail.split(_marker, 1)[1]
            break
    recipe_name = _path_tail.replace("/", "-").removesuffix(".py")
    # Lepton's JobAPI requires RFC-1123 subdomain names (lowercase alnum + -/.,
    # must start/end with alphanumeric). nemo-run's LeptonExecutor.launch
    # sanitizes ``_``/``.`` and truncates to 34 chars but does NOT strip a
    # trailing ``-``, which the API rejects. Pre-truncate/strip here so the
    # name that reaches nemo-run is already short enough to survive its
    # truncation without losing its trailing alphanumeric.
    recipe_name = recipe_name.replace("_", "-").replace(".", "-").lower()
    if len(recipe_name) > 34:
        recipe_name = recipe_name[:34].rstrip("-.")
    recipe_name = recipe_name.strip("-.") or "nemotron-job"
    with run.Experiment(recipe_name) as exp:
        exp.add(script_task, executor=executor, name=recipe_name)
        exp.run(detach=not attached)


# =============================================================================
# Cloud Ray Execution (Lepton + DGX Cloud, via nemo-run RayCluster/RayJob)
# =============================================================================


def execute_cloud_ray(
    script_path: str,
    train_path: Path,
    env: Any,
    env_vars: dict[str, str],
    passthrough: list[str],
    attached: bool,
    *,
    default_image: str | None = None,
    script_resources: Any | None = None,
    startup_commands: list[str] | None = None,
    run_command: str | None = None,
    setup_commands: list[str] | None = None,
) -> None:
    """Execute a Ray recipe (launch='ray') on Lepton / DGX Cloud via nemo-run's
    ``RayCluster`` + ``RayJob`` classes — the same pattern Slurm already uses.

    Source distribution: same chunked-env-var transport as :func:`execute_cloud`.
    Envs propagate to every Ray pod (head + workers) and are inherited by Ray
    actors automatically. No Storage API, no git clone, no PatternPackager.
    """
    import base64
    import time

    from nemo_run.run.ray.cluster import RayCluster
    from nemo_run.run.ray.job import RayJob

    executor_type = _get_env(env, "executor")

    workspace = _derive_cloud_workspace(env)
    nemotron_home = f"{workspace}/_nemotron"
    config_bytes = train_path.read_bytes()
    config_path = _cloud_config_path(nemotron_home, config_bytes)

    env_vars["_NEMOTRON_CONFIG_B64"] = base64.b64encode(config_bytes).decode("ascii")

    # Same source-transport strategy selection as the non-Ray path.
    transport = data_mover.plan_for(
        executor_type=executor_type or "",
        env_vars=env_vars,
        script_path=script_path,
        pod_nemotron_home=nemotron_home,
        repo_root=_get_env(env, "repo_root"),
    )
    # Make source importable on every pod (head + workers) without a per-pod
    # install step; Ray actors inherit this via env_vars.
    env_vars["PYTHONPATH"] = transport.pod_src_root + ":" + env_vars.get("PYTHONPATH", "")

    if executor_type == "lepton":
        executor = _create_lepton_executor(env, env_vars, transport.packager, default_image, script_resources)
    else:
        executor = _create_dgxcloud_executor(env, env_vars, transport.packager, default_image, script_resources)
    executor.launcher = None

    pip_extras = _to_plain(_get_env(env, "pip_extras") or [])

    # Per-pod setup (runs BEFORE ray start). The transport's extraction
    # commands run here so workers have source on disk before Ray actors start.
    pre_ray_commands: list[str] = list(transport.pre_script_cmds)
    for pkg in pip_extras:
        pre_ray_commands.append(_pip_extra_cmd(pkg))
    pre_ray_commands.extend(_git_mount_commands())
    if setup_commands:
        pre_ray_commands.extend(setup_commands)

    # Head command (runs after Ray cluster is up).
    module_path = script_path.replace("src/", "").replace("/", ".").removesuffix(".py")
    default_cmd = f"python -m {module_path} --config {{config}}"
    effective_cmd = run_command or _get_env(env, "run_command") or default_cmd
    script_cmd = effective_cmd.format(
        script=_cloud_script_path(script_path, transport.pod_src_root),
        config=config_path,
    )
    if passthrough:
        script_cmd += " " + " ".join(passthrough)

    head_pip = ["typer", "rich", "pydantic-settings", "shellingham", *pip_extras]
    head_setup = [
        *transport.pre_script_cmds,
        f"pip install -q {' '.join(head_pip)} 2>/dev/null || true",
        f"export PYTHONPATH={transport.pod_src_root}:${{PYTHONPATH:-}}",
        f"mkdir -p {nemotron_home}",
        f"echo $_NEMOTRON_CONFIG_B64 | base64 -d > {config_path}",
    ]
    if transport.source_ready_marker:
        head_setup.append(_ray_node_source_sync_cmd(transport.pod_src_root, transport.source_ready_marker))
    if transport.pod_src_root != "/nemo_run/code/src":
        # Keep rewritten /nemo_run/code/... config paths valid when source was
        # delivered through the cloud chunk transport.
        head_setup.append(
            "mkdir -p /nemo_run/code && rm -rf /nemo_run/code/src && "
            f"ln -s {transport.pod_src_root} /nemo_run/code/src"
        )
    head_setup.append(_transport_env_cleanup_cmd())
    if transport.needs_pwd_symlinks:
        # Native-packager path: source sits at /nemo_run/code/src; symlink it
        # under nemotron_home/src so ${oc.env:PWD}/src/... still resolves.
        head_setup.append(_pwd_symlink_cmd(nemotron_home, transport.pod_src_root))
    if startup_commands:
        head_setup.extend(startup_commands)
    full_cmd = " && ".join(
        [
            *head_setup,
            f"export PWD={nemotron_home} && cd {nemotron_home}",
            script_cmd,
        ]
    )

    # Note: we deliberately do NOT forward env_vars through Ray's job
    # ``runtime_env``. nemo-rl's ``VllmAsyncGenerationWorker`` calls
    # ``ray.init(runtime_env=...)`` itself, and Ray can't merge two
    # runtime_envs that both set env_vars. Env vars are already present on
    # the head pod via ``LeptonExecutor.env_vars``, so the entrypoint
    # inherits them naturally; Ray actors inherit from there.

    # Derive a short, RFC-1123-friendly job/cluster name from the script's
    # tail. Strip whichever marker the script lives under so absolute repo
    # paths don't leak into Lepton resource names.
    _path_tail = script_path
    for _marker in ("src/nemotron/recipes/", "src/nemotron/steps/"):
        if _marker in _path_tail:
            _path_tail = _path_tail.split(_marker, 1)[1]
            break
    recipe_name = _path_tail.replace("/", "-").removesuffix(".py")
    stamp = int(time.time())
    existing_cluster = _get_env(env, "existing_ray_cluster") or os.environ.get("NEMOTRON_EXISTING_RAY_CLUSTER")

    def _sanitize(raw: str) -> str:
        # Lepton requires RFC-1123 subdomain: lowercase alnum/dash/dot,
        # must start and end with alphanumeric. Truncation can leave a
        # trailing "-" or ".", which the API rejects.
        cleaned = raw.replace("_", "-").replace(".", "-").lower()[:35]
        return cleaned.strip("-.") or "nemotron"

    def _sanitize_with_stamp(prefix: str, suffix: str) -> str:
        """Sanitize ``{prefix}-{suffix}`` and preserve ``suffix`` under the
        35-char limit by truncating the prefix first.
        """
        cleaned_prefix = prefix.replace("_", "-").replace(".", "-").lower()
        cleaned_suffix = suffix.replace("_", "-").replace(".", "-").lower()
        # Reserve space for suffix + connecting dash.
        budget = 35 - len(cleaned_suffix) - 1
        if budget < 1:
            # Suffix alone exceeds budget — give up and just use sanitized full.
            return _sanitize(f"{prefix}-{suffix}")
        cleaned_prefix = cleaned_prefix[:budget].rstrip("-.")
        return f"{cleaned_prefix}-{cleaned_suffix}".strip("-.") or "nemotron"

    if existing_cluster:
        cluster_name = str(existing_cluster)
    else:
        cluster_name = _sanitize_with_stamp(recipe_name, str(stamp))
    job_name = _sanitize_with_stamp(f"{recipe_name}-job", str(stamp))

    # For Lepton: spin a RayCluster and submit a RayJob to it.
    # For DGXCloud: RayJob alone (DGXCloudRayCluster is a no-op placeholder in
    # nemo-run; DGXCloudRayJob creates its own distributed workload).
    cluster = None
    if executor_type == "lepton" and not existing_cluster:
        cluster = RayCluster(name=cluster_name, executor=executor)
        typer.echo(f"[ray] starting RayCluster {cluster_name} (timeout 1800s)...")
        try:
            cluster.start(pre_ray_start_commands=pre_ray_commands, timeout=1800)
        except Exception as e:
            if "already exists" not in str(e).lower():
                raise
            typer.echo(f"[ray] RayCluster {cluster_name} already exists; reusing")
    elif executor_type == "lepton" and existing_cluster:
        typer.echo(f"[ray] reusing existing RayCluster {cluster_name}")

    if executor_type == "lepton":
        ray_job = RayJob(name=job_name, executor=executor, cluster_name=cluster_name)
    else:
        ray_job = RayJob(
            name=job_name,
            executor=executor,
            pre_ray_start_commands=pre_ray_commands,
        )

    # Passing a non-empty workdir makes Ray's JobSubmissionClient add
    # ``working_dir`` to the job's runtime_env. vLLM's internal ``ray.init``
    # inside each generation actor has its OWN runtime_env that Ray can't
    # merge with one that also has ``working_dir`` — it fails with
    # "Failed to merge the Job's runtime env". Workaround: pass empty
    # workdir so the job's runtime_env stays empty. Source is already on
    # every pod via the chunked env-var transport (or the fallback packager),
    # so Ray actors can import ``nemotron.*`` directly.
    typer.echo(f"[ray] submitting RayJob {job_name} (no workdir; source via env-var chunks)")
    ray_job.start(
        command=full_cmd,
        workdir="",
    )
    typer.echo(f"[ray] submission_id={getattr(ray_job, 'submission_id', None)}")

    if attached:
        try:
            final_state = _wait_for_ray_job(ray_job)
            _write_ray_job_logs(ray_job, os.environ.get("NEMOTRON_RAY_LOG_PATH"))
        except KeyboardInterrupt:
            typer.echo("\n[info] Detaching. Job continues running.")
            raise typer.Exit(0) from None
        finally:
            if cluster is not None:
                typer.echo(f"[ray] stopping RayCluster {cluster_name} (suspend, keep resource)...")
                try:
                    if executor_type == "lepton":
                        _suspend_lepton_ray_cluster(cluster_name)
                    else:
                        cluster.stop()
                except Exception as exc:  # noqa: BLE001
                    typer.echo(f"[ray] failed to stop RayCluster {cluster_name} ({type(exc).__name__}: {exc})")
        if final_state in {"FAILED", "STOPPED", "CANCELLED", "TIMEOUT", "NOT_FOUND"}:
            raise RuntimeError(f"Ray job {job_name} ended in {final_state}")


def _wait_for_ray_job(ray_job: Any, *, poll_seconds: int = 30) -> str:
    """Wait for a RayJob without streaming its logs to the submit terminal."""
    import time

    terminal_states = {
        "SUCCEEDED",
        "COMPLETED",
        "FAILED",
        "STOPPED",
        "CANCELLED",
        "TIMEOUT",
        "NOT_FOUND",
    }
    last_state: str | None = None
    while True:
        state = _ray_job_status_state(ray_job.status(display=False))
        if state != last_state:
            typer.echo(f"[ray] state={state}")
            last_state = state
        if state in terminal_states:
            return state
        time.sleep(poll_seconds)


def _ray_job_status_state(status: Any) -> str:
    """Normalize nemo-run Ray status return shapes."""
    if isinstance(status, dict):
        return str(status.get("state") or status.get("status") or status.get("job_status") or "UNKNOWN")
    return str(getattr(status, "value", status))


def _write_ray_job_logs(ray_job: Any, log_path: str | None) -> None:
    """Persist Ray job logs for report artifacts without printing them."""
    if not log_path:
        return
    try:
        submission_id = getattr(ray_job, "submission_id", None) or getattr(
            ray_job.backend,
            "submission_id",
            None,
        )
        if not submission_id:
            return
        logs = ray_job.backend._ray_client().get_job_logs(submission_id)
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(logs, encoding="utf-8")
        typer.echo(f"[ray] logs={path}")
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"[ray] failed to save logs ({type(exc).__name__}: {exc})")


def _suspend_lepton_ray_cluster(cluster_name: str) -> None:
    """Suspend a Lepton RayCluster without deleting its API object."""
    from leptonai.api.v2.client import APIClient

    client = APIClient()
    # The SDK update helper currently validates only worker min_replicas
    # updates, but the API accepts a merge patch for spec.suspend.
    client.raycluster._patch(f"/rayclusters/{cluster_name}", json={"spec": {"suspend": True}})


# =============================================================================
# Local Execution
# =============================================================================


def execute_uv_local(
    *,
    script_path: str | Path,
    stage_dir: str | Path,
    repo_root: str | Path,
    train_path: Path,
    passthrough: list[str],
    extra_with: list[str] | None = None,
    extras: list[str] | None = None,
    pre_script_args: list[str] | None = None,
    env_vars: dict[str, str] | None = None,
    locked: bool = False,
    isolate_environment: bool = False,
) -> None:
    """Execute a stage script locally with its stage-local UV project.

    Set ``isolate_environment`` to ignore ``UV_PROJECT_ENVIRONMENT`` when
    selecting the project's environment. Other environment settings, including
    ``PYTHONPATH`` for external task modules, remain available to the script.
    """
    uv_cmd = shutil.which("uv") or "uv"
    stage_dir = Path(stage_dir)
    repo_root = Path(repo_root)
    script = Path(script_path)
    if not script.is_absolute():
        repo_script = repo_root / script
        script = repo_script if repo_script.exists() else stage_dir / script

    cmd = [uv_cmd, "run"]
    if locked:
        cmd.append("--locked")
    for item in extra_with or []:
        cmd.extend(["--with", item])
    cmd.extend(["--project", str(stage_dir)])
    for extra in extras or []:
        cmd.extend(["--extra", extra])
    pre_script_args = pre_script_args or []
    cmd.extend(pre_script_args)
    if not pre_script_args:
        cmd.append("python")
    cmd.extend([str(script), "--config", str(train_path), *passthrough])

    env = os.environ.copy()
    if env_vars:
        env.update(env_vars)
    # Avoid leaking an ambient venv into the stage-local project environment.
    env.pop("VIRTUAL_ENV", None)
    if isolate_environment:
        env.pop("UV_PROJECT_ENVIRONMENT", None)
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = os.pathsep.join(part for part in [src_path, env.get("PYTHONPATH", "")] if part)

    typer.echo(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env)
    raise typer.Exit(result.returncode)


def _repo_root_for_script(script_path: Path) -> Path:
    """Find the source checkout root for an absolute script path."""
    for parent in [script_path.parent, *script_path.parents]:
        if (parent / "pyproject.toml").exists() and (parent / "src" / "nemotron").exists():
            return parent
    return script_path.parents[4]


def execute_uv_local_from_spec(
    *,
    spec: Any,
    train_path: Path,
    passthrough: list[str],
    extra_with: list[str] | None = None,
    extras: list[str] | None = None,
    torchrun_nproc_per_node: str | int | None = None,
    env_vars: dict[str, str] | None = None,
    locked: bool = False,
    isolate_environment: bool = False,
) -> None:
    """Execute a parsed runspec locally using its launch mode and resources.

    ``isolate_environment`` forwards the project-environment isolation option
    from :func:`execute_uv_local` without removing external task import paths.
    """
    script_path = Path(spec.script_path)
    stage_dir = script_path.parent
    repo_root = _repo_root_for_script(script_path)

    pre_script_args: list[str] = []
    if getattr(getattr(spec, "run", None), "launch", None) == "torchrun":
        nproc = torchrun_nproc_per_node
        if nproc is None:
            nproc = getattr(getattr(spec, "resources", None), "gpus_per_node", None) or 1
        pre_script_args = [
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
        ]

    execute_uv_local(
        script_path=str(script_path),
        stage_dir=stage_dir,
        repo_root=repo_root,
        train_path=train_path,
        passthrough=passthrough,
        extra_with=extra_with,
        extras=extras,
        pre_script_args=pre_script_args,
        env_vars=env_vars,
        locked=locked,
        isolate_environment=isolate_environment,
    )


def execute_local(
    script_path: str,
    train_path: Path,
    passthrough: list[str],
    *,
    torchrun: bool = True,
    env_vars: dict[str, str] | None = None,
    startup_commands: list[str] | None = None,
) -> None:
    """Execute script locally via subprocess.

    Args:
        script_path: Path to the training script
        train_path: Path to the saved train.yaml
        passthrough: Additional args to pass to script
        torchrun: Whether to use torchrun launcher
        env_vars: Environment variables to set
        startup_commands: Shell commands to run before training
    """
    import sys

    # Set env vars so subprocess inherits them (wandb, HF tokens, etc.)
    if env_vars:
        os.environ.update(env_vars)

    # Run startup commands before training
    if startup_commands:
        run_startup_commands_local(startup_commands)

    if torchrun:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=1",
            script_path,
            "--config",
            str(train_path),
            *passthrough,
        ]
    else:
        cmd = [
            sys.executable,
            script_path,
            "--config",
            str(train_path),
            *passthrough,
        ]

    typer.echo(f"Executing: {' '.join(cmd)}")

    result = subprocess.run(cmd)
    raise typer.Exit(result.returncode)
