from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALLER = REPO_ROOT / "install.ps1"
MANAGER = REPO_ROOT / "manager.ps1"


def _run_installer(
    *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(INSTALLER),
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=full_env,
    )


def _make_fake_portable(root: Path) -> Path:
    src = root / "resources" / "src"
    (src / "packages" / "chaiNNer_pytorch").mkdir(parents=True)
    (src / "packages" / "chaiNNer_pytorch" / "__init__.py").write_text(
        "# upstream Rift73 sentinel\n", encoding="utf-8"
    )
    # A fake embedded site-packages that must never be touched.
    site = root / "python" / "python" / "site-packages"
    site.mkdir(parents=True)
    (site / "sentinel.txt").write_text("do-not-touch", encoding="utf-8")
    return src


def _build_diffsynth_zip(path: Path) -> None:
    root = "DiffSynth-Studio-deadbeef/"
    with zipfile.ZipFile(path, "w") as zf:
        # Real GitHub archives contain explicit directory entries; the
        # installer must apply the exclude globs to them as well, otherwise an
        # excluded folder survives as an empty directory.
        zf.writestr(root + "diffsynth/", "")
        zf.writestr(root + "diffsynth/extensions/", "")
        zf.writestr(root + "diffsynth/extensions/entropack/", "")
        zf.writestr(root + "diffsynth/core/__pycache__/", "")
        zf.writestr(root + "diffsynth/__init__.py", "from .core import ModelConfig\n")
        zf.writestr(
            root + "diffsynth/core/__init__.py",
            "class ModelConfig:\n    pass\n",
        )
        zf.writestr(root + "diffsynth/pipelines/__init__.py", "")
        zf.writestr(
            root + "diffsynth/pipelines/qwen_image_21.py",
            "class QwenImage21Pipeline:\n    pass\n",
        )
        zf.writestr(root + "diffsynth/diffusion/__init__.py", "")
        zf.writestr(
            root + "diffsynth/diffusion/template.py",
            "class TemplatePipeline:\n    pass\n",
        )
        zf.writestr(root + "diffsynth/models/__init__.py", "")
        # entropack must be excluded by the installer.
        zf.writestr(
            root + "diffsynth/extensions/entropack/__init__.py",
            "raise RuntimeError('x')\n",
        )
        zf.writestr(root + "examples/demo.py", "print('demo')\n")


def _build_wheel(
    path: Path,
    *,
    name: str,
    version: str,
    extra_purelib: str,
) -> None:
    dist_info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{name}/__init__.py", f"__version__ = '{version}'\n")
        zf.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        )
        zf.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: chaiNNer-test\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n",
        )
        # *.data/purelib content must be promoted into the vendor root.
        zf.writestr(f"{name}-{version}.data/purelib/{extra_purelib}/__init__.py", "")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_test_manifest(
    path: Path,
    *,
    diffsynth_zip: Path,
    wheels: list[tuple[Path, str, str]],
) -> None:
    wheel_entries = []
    for wheel_path, name, version in wheels:
        wheel_entries.append(
            {
                "filename": wheel_path.name,
                "url": "https://invalid.example/wheel.whl",
                "sha256": _sha256(wheel_path),
            }
        )
    manifest = {
        "schema_version": 2,
        "pack_name": "chaiNNer-C-Addons-test",
        "repository": "test/repo",
        "addons_namespace": "_chainner_addons",
        "shared_libs": [
            {
                "id": "generative_core",
                "source_dir": "addons/generative_core/_generative_core",
                "target_subpackage": "generative_core",
                "for_addons": ["sdcpp", "diffsynth"],
                "entrypoints": [
                    {
                        "source": (
                            "addons/generative_core/entrypoints/"
                            "chaiNNer_pytorch/sdcpp_addon.py"
                        ),
                        "target": "packages/chaiNNer_pytorch/sdcpp_addon.py",
                    }
                ],
            }
        ],
        "addons": [
            {
                "id": "sdcpp",
                "stage": 1,
                "status": "ready",
                "enabled_by_default": True,
                "title": "SD.cpp (test)",
                "source_dir": "addons/sdcpp/_sdcpp_addon",
                "target_subpackage": "sdcpp",
            },
            {
                "id": "diffsynth",
                "stage": 1,
                "status": "ready",
                "enabled_by_default": False,
                "title": "DiffSynth (test)",
                "source_dir": "addons/diffsynth/_diffsynth_addon",
                "target_subpackage": "diffsynth",
                "vendor_archives": [
                    {
                        "id": "diffsynth",
                        "bundled_dir": str(diffsynth_zip),
                        "extract_subpath": "diffsynth",
                        "target_subdir": "_vendor/diffsynth",
                        "cache_key": "test",
                        "exclude_globs": ["**/entropack/**", "**/__pycache__/**"],
                    }
                ],
                "vendor_wheels": wheel_entries,
                "smoke_test": {
                    "kind": "diffsynth",
                    "vendor_checks": ["peft", "ftfy", "wcwidth", "diffsynth"],
                    "expected_symbols": [
                        "diffsynth.pipelines.qwen_image_21.QwenImage21Pipeline",
                        "diffsynth.diffusion.template.TemplatePipeline",
                    ],
                    "metadata_versions": {"peft": "0.22.0"},
                    "vendor_dist_versions": {
                        "peft": "0.22.0",
                        "ftfy": "6.3.1",
                        "wcwidth": "0.9.5",
                    },
                },
            },
        ],
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _prepare_fixtures(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    diffsynth_zip = tmp_path / "diffsynth.zip"
    _build_diffsynth_zip(diffsynth_zip)

    wheel_cache = tmp_path / "wheel-cache"
    wheel_cache.mkdir()
    wheels = [
        (wheel_cache / "peft-0.22.0-py3-none-any.whl", "peft", "0.22.0"),
        (wheel_cache / "ftfy-6.3.1-py3-none-any.whl", "ftfy", "6.3.1"),
        (wheel_cache / "wcwidth-0.9.5-cp310-abi3-win_amd64.whl", "wcwidth", "0.9.5"),
    ]
    for wheel_path, name, version in wheels:
        _build_wheel(
            wheel_path,
            name=name,
            version=version,
            extra_purelib=f"{name}_extra",
        )

    manifest = tmp_path / "addons.test.json"
    _write_test_manifest(manifest, diffsynth_zip=diffsynth_zip, wheels=wheels)

    env = {
        "CHAINNER_ADDONS_WHEEL_CACHE": str(wheel_cache),
        "CHAINNER_ADDONS_VENDOR_CACHE": str(tmp_path / "vendor-cache"),
    }
    return manifest, diffsynth_zip, env


def test_diffsynth_vendor_install_is_zero_pip(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    src = _make_fake_portable(portable)
    sentinel = src / "packages" / "chaiNNer_pytorch" / "__init__.py"
    before = sentinel.read_text(encoding="utf-8")
    site_sentinel = portable / "python" / "python" / "site-packages" / "sentinel.txt"

    manifest, _zip, env = _prepare_fixtures(tmp_path)

    res = _run_installer(
        "-Target",
        str(portable),
        "-ManifestPath",
        str(manifest),
        "-Addons",
        "diffsynth",
        "-PythonExe",
        sys.executable,
        "-SmokeTest",
        env=env,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    vendor = src / "_chainner_addons" / "diffsynth" / "_vendor"
    # DiffSynth package extracted.
    assert (vendor / "diffsynth" / "__init__.py").is_file()
    # entropack strictly excluded - including the empty directory it leaves in
    # a real GitHub archive. (__pycache__ is not asserted here: the smoke test
    # imports the vendored package and Python creates it again.)
    assert not (vendor / "diffsynth" / "extensions" / "entropack").exists()
    # Wheels unpacked with dist-info preserved (importlib.metadata works).
    assert (vendor / "peft-0.22.0.dist-info" / "METADATA").is_file()
    assert (vendor / "ftfy-6.3.1.dist-info" / "METADATA").is_file()
    assert (vendor / "wcwidth-0.9.5.dist-info" / "METADATA").is_file()
    # *.data/purelib promoted into the vendor root, .data removed.
    assert (vendor / "peft_extra" / "__init__.py").is_file()
    assert not (vendor / "peft-0.22.0.data").exists()
    # Zero pip: no site-packages mutation, no [PIP] in the log.
    assert site_sentinel.read_text(encoding="utf-8") == "do-not-touch"
    assert "[PIP]" not in (res.stdout + res.stderr)
    assert sentinel.read_text(encoding="utf-8") == before

    # The generative_core shared lib + entrypoint were installed too.
    assert (src / "_chainner_addons" / "generative_core" / "__init__.py").is_file()
    assert (src / "packages" / "chaiNNer_pytorch" / "sdcpp_addon.py").is_file()
    # The SD.cpp engine package itself is NOT installed by a diffsynth-only install.
    assert not (src / "_chainner_addons" / "sdcpp").exists()

    manifest_file = src / "_chainner_addons" / "installed_manifest.json"
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert data["installed_ids"] == ["diffsynth"]
    assert "diffsynth" in data["addons"]
    assert "generative_core" in data["shared_libs"]


def test_manifest_merge_and_selective_uninstall(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    src = _make_fake_portable(portable)
    manifest, _zip, env = _prepare_fixtures(tmp_path)
    manifest_file = src / "_chainner_addons" / "installed_manifest.json"

    # 1. Install sdcpp only.
    r1 = _run_installer(
        "-Target",
        str(portable),
        "-ManifestPath",
        str(manifest),
        "-Addons",
        "sdcpp",
        env=env,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    d1 = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert d1["installed_ids"] == ["sdcpp"]

    # 2. Install diffsynth: sdcpp must be kept (merge, not wipe).
    r2 = _run_installer(
        "-Target",
        str(portable),
        "-ManifestPath",
        str(manifest),
        "-Addons",
        "diffsynth",
        env=env,
    )
    assert r2.returncode == 0, r2.stderr + r2.stdout
    d2 = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert set(d2["installed_ids"]) == {"sdcpp", "diffsynth"}
    assert "generative_core" in d2["shared_libs"]
    assert set(d2["shared_libs"]["generative_core"]["dependents"]) == {
        "sdcpp",
        "diffsynth",
    }
    assert (src / "_chainner_addons" / "sdcpp" / "nodes" / "load_model.py").is_file()
    assert (src / "_chainner_addons" / "diffsynth" / "_vendor" / "diffsynth").is_dir()

    # 3. Uninstall diffsynth only: sdcpp + generative_core stay intact.
    r3 = _run_installer(
        "-Target",
        str(portable),
        "-ManifestPath",
        str(manifest),
        "-Uninstall",
        "-Addons",
        "diffsynth",
        env=env,
    )
    assert r3.returncode == 0, r3.stderr + r3.stdout
    d3 = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert d3["installed_ids"] == ["sdcpp"]
    assert "generative_core" in d3["shared_libs"]
    assert not (src / "_chainner_addons" / "diffsynth").exists()
    assert (src / "_chainner_addons" / "sdcpp" / "nodes" / "load_model.py").is_file()
    assert (src / "_chainner_addons" / "generative_core" / "__init__.py").is_file()

    # 4. Full uninstall removes everything cleanly.
    r4 = _run_installer(
        "-Target", str(portable), "-ManifestPath", str(manifest), "-Uninstall", env=env
    )
    assert r4.returncode == 0, r4.stderr + r4.stdout
    assert not (src / "_chainner_addons").exists()


def test_vendor_wheel_sha_mismatch_is_rejected(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    _make_fake_portable(portable)
    manifest, _zip, env = _prepare_fixtures(tmp_path)

    # Corrupt the manifest hash for the first wheel.
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["addons"][1]["vendor_wheels"][0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(data), encoding="utf-8")

    res = _run_installer(
        "-Target",
        str(portable),
        "-ManifestPath",
        str(manifest),
        "-Addons",
        "diffsynth",
        env=env,
    )
    assert res.returncode != 0
    assert "SHA-256 mismatch" in (res.stdout + res.stderr)


def test_manager_ui_gating_logic_parses_and_reports() -> None:
    # The manager must parse cleanly and expose the gating helper.
    errors = (
        "$errors = $null; "
        "$null = [System.Management.Automation.Language.Parser]::ParseFile("
        f"{str(MANAGER)!r}, [ref]$null, [ref]$errors); "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", errors],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    text = MANAGER.read_text(encoding="utf-8")
    assert "Update-OptionsAvailability" in text
    assert "binary_release" in text
    assert "optional_pip" in text
