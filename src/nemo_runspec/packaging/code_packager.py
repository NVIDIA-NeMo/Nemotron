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

# Copyright (c) Nemotron Contributors
# SPDX-License-Identifier: MIT

"""nemo-run packager that bundles the nemotron repo for remote execution."""

from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path
from subprocess import CalledProcessError

from nemo_run.core.packaging import Packager


@dataclass(kw_only=True)
class CodePackager(Packager):
    """Package the repo codebase for remote execution.

    This is intended for recipes that need local imports (e.g. data prep).
    It bundles the full repo tree while excluding a small set of directories,
    and writes a thin `main.py` launcher that ensures `src/` is on `sys.path`.
    """

    script_path: str
    train_path: str
    exit_code_file: str | None = None
    exclude_dirs: tuple[str, ...] = ("usage-cookbook", "use-case-examples")

    def package(self, path: Path, job_dir: str, name: str) -> str:
        repo_root = Path(path)
        output_file = Path(job_dir) / f"{name}.tar.gz"
        if output_file.exists():
            return str(output_file)

        job_dir_path = Path(job_dir).resolve()
        launcher = self._build_launcher(repo_root)

        from nemo_runspec.packaging import REMOTE_CONFIG, REMOTE_SCRIPT

        with tarfile.open(output_file, "w:gz") as tf:
            tf.addfile(self._tarinfo_for_text(REMOTE_SCRIPT, launcher), self._bytes_io(launcher))
            tf.add(Path(self.train_path), arcname=REMOTE_CONFIG)

            for rel in self._iter_repo_paths(repo_root):
                if self._is_excluded(rel):
                    continue
                file_path = repo_root / rel

                # Avoid accidentally packaging local run outputs and the tarball itself.
                try:
                    file_resolved = file_path.resolve()
                    if job_dir_path == file_resolved or job_dir_path in file_resolved.parents:
                        continue
                except Exception:
                    pass

                if not file_path.exists():
                    continue
                tf.add(file_path, arcname=str(rel), recursive=False)

        return str(output_file)

    def _is_excluded(self, rel: Path) -> bool:
        parts = rel.parts
        for d in self.exclude_dirs:
            if parts and parts[0] == d:
                return True
        return False

    def _build_launcher(self, repo_root: Path) -> str:
        script_file = Path(self.script_path)
        if not script_file.is_absolute():
            script_file = repo_root / self.script_path

        rel_script = script_file.relative_to(repo_root)

        completion = ""
        if self.exit_code_file:
            if Path(self.exit_code_file).name != self.exit_code_file:
                raise ValueError("exit_code_file must be a filename")
            completion = (
                "with open(os.path.join(ROOT, " + repr(self.exit_code_file) + "), 'w') as stream:\n"
                "    stream.write(str(result.returncode))\n"
            )
        # The launcher runs in the extracted package root.
        # Change working directory to ROOT so ${oc.env:PWD} resolves correctly.
        # Always run script in subprocess to ensure clean Python environment.
        return (
            "from __future__ import annotations\n\n"
            "import os\n"
            "import subprocess\n"
            "import sys\n\n"
            "ROOT = os.path.dirname(__file__)\n"
            "os.chdir(ROOT)\n"
            "print('[launcher] Starting...', file=sys.stderr)\n\n"
            "# Run script in subprocess for clean environment\n"
            "script_path = os.path.join(ROOT, " + repr(rel_script.as_posix()) + ")\n"
            "config_path = os.path.join(ROOT, 'config.yaml')\n"
            "env = os.environ.copy()\n"
            "env['PWD'] = os.getcwd()\n"
            "env['PYTHONPATH'] = os.pathsep.join([ROOT, os.path.join(ROOT, 'src')])"
            " + os.pathsep + env.get('PYTHONPATH', '')\n"
            "result = subprocess.run(\n"
            "    [sys.executable, script_path, '--config', config_path] + sys.argv[1:],\n"
            "    env=env,\n"
            ")\n" + completion + "sys.exit(result.returncode)\n"
        )

    def _iter_repo_paths(self, repo_root: Path):
        """Yield repo-relative paths to include.

        Prefer git-aware file listing when available to avoid packaging ignored
        run outputs (e.g. output/, artifacts/, wandb/).
        Also includes submodule contents.
        """
        git_dir = repo_root / ".git"
        if git_dir.exists():
            try:
                tracked = self._git_ls_files(repo_root)
                others = self._git_ls_files(repo_root, others=True)
                # Also get submodule contents
                submodule_files = self._git_ls_files_with_submodules(repo_root)
                yield from sorted({*tracked, *others, *submodule_files})
                return
            except (CalledProcessError, FileNotFoundError, OSError):
                pass

        for p in repo_root.rglob("*"):
            yield p.relative_to(repo_root)

    @staticmethod
    def _git_ls_files(repo_root: Path, *, others: bool = False) -> list[Path]:
        import subprocess

        cmd = ["git", "-C", str(repo_root), "ls-files", "-z"]
        if others:
            cmd.extend(["--others", "--exclude-standard"])

        out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
        result: list[Path] = []
        for chunk in out.split(b"\x00"):
            if not chunk:
                continue
            result.append(Path(chunk.decode("utf-8")))
        return result

    @staticmethod
    def _git_ls_files_with_submodules(repo_root: Path) -> list[Path]:
        """Get files from git submodules.

        Uses git ls-files --recurse-submodules to get all tracked files
        including those in submodules.
        """
        import subprocess

        try:
            cmd = ["git", "-C", str(repo_root), "ls-files", "-z", "--recurse-submodules"]
            out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
            result: list[Path] = []
            for chunk in out.split(b"\x00"):
                if not chunk:
                    continue
                result.append(Path(chunk.decode("utf-8")))
            return result
        except (CalledProcessError, FileNotFoundError, OSError):
            # Fallback: manually iterate submodules
            return CodePackager._iter_submodule_files(repo_root)

    @staticmethod
    def _iter_submodule_files(repo_root: Path) -> list[Path]:
        """Fallback: iterate submodule directories directly."""
        import subprocess

        result: list[Path] = []
        try:
            # Get list of submodule paths
            cmd = ["git", "-C", str(repo_root), "submodule", "foreach", "--quiet", "echo $sm_path"]
            out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
            submodule_paths = [p.strip() for p in out.decode("utf-8").split("\n") if p.strip()]

            for sm_path in submodule_paths:
                sm_dir = repo_root / sm_path
                if sm_dir.exists():
                    # Get tracked files in this submodule
                    sm_files = CodePackager._git_ls_files(sm_dir)
                    for f in sm_files:
                        result.append(Path(sm_path) / f)
        except (CalledProcessError, FileNotFoundError, OSError):
            pass

        return result

    @staticmethod
    def _tarinfo_for_text(name: str, text: str) -> tarfile.TarInfo:
        info = tarfile.TarInfo(name=name)
        data = text.encode("utf-8")
        info.size = len(data)
        info.mode = 0o644
        return info

    @staticmethod
    def _bytes_io(text: str):
        import io

        return io.BytesIO(text.encode("utf-8"))


__all__ = ["CodePackager"]
