"""Offline local bundle builder and installed-wheel verifier. No Git/SSH mutations."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


TESTS = ("test_silu_policy.py", "test_silu_training_adapter.py",
         "test_admission_records.py", "test_multi_operator.py", "test_training_config.py",
         "test_startup.py", "test_model_safety.py", "test_step_guard.py", "test_workload.py",
         "test_public_entry.py", "test_training_callback.py", "test_environment_overlay.py",
         "test_embedding.py", "test_embedding_config.py")
COMPAT = ("_adapter_package.py", "silu_policy.py", "silu_training_adapter.py", "admission_records.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory; must not exist")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output exists; use a fresh path to preserve previous evidence")
    root = Path(__file__).resolve().parents[1]
    output.mkdir(parents=True)
    summary = {"overall": "ERROR", "scope": "CPU installed-wheel controls, not NPU acceptance",
               "commands": [], "python": sys.version, "platform": platform.platform()}
    def run(name, command, env=None):
        with (output / (name + ".log")).open("x") as log:
            result = subprocess.run(command, cwd=output, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=180)
        summary["commands"].append({"name": name, "command": command, "exit_code": result.returncode})
        if result.returncode:
            raise RuntimeError(name + " failed; see log")
    try:
        # Build from a private source snapshot, never modify the live checkout.
        source = output / "source"
        source.mkdir()
        shutil.copytree(root / "src/flagrt_adapter", source / "src/flagrt_adapter",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(root / "pyproject.toml", source / "pyproject.toml")
        (source / "tools").mkdir()
        shutil.copy2(Path(__file__), source / "tools/build_local.py")
        shutil.copy2(root / "tools/train_with_adapter.py", source / "tools/train_with_adapter.py")
        (source / "probes").mkdir()
        for name in TESTS + COMPAT:
            shutil.copy2(root / "probes" / name, source / "probes" / name)
        shutil.copytree(root / "demo", source / "demo")
        shutil.copy2(root / "PACKAGE.md", source / "PACKAGE.md")
        for name in ("README.md", "RELEASE.md"):
            shutil.copy2(root / name, source / name)
        shutil.copytree(root / "docs", source / "docs",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        tests = output / "tests"
        tests.mkdir()
        for name in TESTS + COMPAT:
            shutil.copy2(root / "probes" / name, tests / name)
        shutil.copytree(root / "demo", output / "demo")
        shutil.copy2(root / "PACKAGE.md", output / "README.md")
        summary["source_sha256"] = {str(p.relative_to(source)): digest(p)
                                     for p in sorted(source.rglob("*")) if p.is_file()}
        summary["dependencies"] = {name: importlib.metadata.version(name)
                                    for name in ("torch", "setuptools", "pip", "wheel")}
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(PYTHONDONTWRITEBYTECODE="1", PIP_NO_INDEX="1")
        run("build", [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                      "--no-index", "--wheel-dir", str(output / "wheels"), str(source)], env)
        wheels = list((output / "wheels").glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError("Expected exactly one wheel")
        wheel = wheels[0]
        summary["wheel"] = {"filename": wheel.name, "sha256": digest(wheel)}
        installed = output / "installed"
        run("install", [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                        "--target", str(installed), str(wheel)], env)
        env.update(PYTHONPATH=str(installed), FLAGRT_ADAPTER_INSTALLED_ONLY="1",
                   FLAGRT_ADAPTER_INSTALL_ROOT=str(installed))
        run("import", [sys.executable, "-B", "-c",
            "import flagrt_adapter, sys; from pathlib import Path; "
            "assert 'torch' not in sys.modules; "
            "assert Path(sys.argv[1]).resolve() in Path(flagrt_adapter.__file__).resolve().parents; "
            "print(flagrt_adapter.__file__)", str(installed)], env)
        for test in TESTS:
            run(test[:-3], [sys.executable, "-B", "-m", "unittest", "discover",
                           "-s", str(tests), "-p", test, "-v"], env)
        run("demo", [sys.executable, "-B", str(output / "demo/native_cpu.py")], env)
        run("callback-demo", [sys.executable, "-B", str(output / "demo/training_callback_cpu.py")], env)
        run("training-cli-help", [sys.executable, "-B", "-m", "flagrt_adapter.train_cli", "--help"], env)
        run("training-console-help", [str(installed / "bin/flagrt-adapter-train"), "--help"], env)
        # Snapshot hash changes invalidate the report, even if tests were green.
        for path, sha in summary["source_sha256"].items():
            if digest(source / path) != sha or digest(root / path) != sha:
                raise RuntimeError("Source changed during build/test")
        summary["overall"] = "PASS"
    except (Exception, KeyboardInterrupt) as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        (output / "local.baseline.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("overall:", summary["overall"], "evidence:", output)
    return 0 if summary["overall"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
