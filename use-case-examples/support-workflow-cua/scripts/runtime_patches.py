"""Apply tutorial patches only to known source bytes at the pinned revision."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def verify_or_apply(repo, apply=False):
    expected = "6331e5bf6f40910e48ae1e4411c2125ab45882fd"
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise RuntimeError(f"Expected {expected} in {repo}, found {actual}")
    patches = ROOT / "patches"
    for name, entry in json.loads((patches / "runtime.json").read_text()).items():
        checkout = repo / entry.get("repo", ".")
        if "revision" in entry:
            head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
            if head != entry["revision"]:
                raise RuntimeError(f"Unexpected submodule revision at {checkout}: {head}")
        target = repo / name
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if apply and digest == entry["before"]:
            subprocess.run(["git", "apply", "--check", str(patches / entry["patch"])], cwd=checkout, check=True)
            subprocess.run(["git", "apply", str(patches / entry["patch"])], cwd=checkout, check=True)
        if hashlib.sha256(target.read_bytes()).hexdigest() != entry["after"]:
            raise RuntimeError(f"Unexpected runtime source for {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--rl-root", type=Path, default=Path("/opt/nemo-rl"))
    args = parser.parse_args()
    verify_or_apply(args.rl_root, args.apply)
