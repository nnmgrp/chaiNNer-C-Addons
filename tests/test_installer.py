from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALLER = REPO_ROOT / "install.ps1"
MANAGER = REPO_ROOT / "manager.ps1"


def _run_installer(*args: str) -> subprocess.CompletedProcess[str]:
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
    )


def _make_fake_portable(root: Path) -> Path:
    src = root / "resources" / "src"
    (src / "packages" / "chaiNNer_pytorch").mkdir(parents=True)
    sentinel = src / "packages" / "chaiNNer_pytorch" / "__init__.py"
    sentinel.write_text("# upstream Rift73 sentinel\n", encoding="utf-8")
    return src


def test_installer_dry_run_makes_no_changes(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    src = _make_fake_portable(portable)

    result = _run_installer("-Target", str(portable), "-DryRun")

    assert result.returncode == 0, result.stderr + result.stdout
    assert not (src / "_chainner_addons").exists()
    assert not (src / "packages" / "chaiNNer_pytorch" / "sdcpp_addon.py").exists()


def test_installer_copy_install_and_clean_uninstall(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    src = _make_fake_portable(portable)
    sentinel = src / "packages" / "chaiNNer_pytorch" / "__init__.py"
    before_text = sentinel.read_text(encoding="utf-8")

    install = _run_installer("-Target", str(portable), "-Mode", "copy")
    assert install.returncode == 0, install.stderr + install.stdout

    # Upstream file untouched.
    assert sentinel.read_text(encoding="utf-8") == before_text

    # Addon namespace, shared spandrel_diff library, entrypoint and manifest exist.
    entrypoint = src / "packages" / "chaiNNer_pytorch" / "sdcpp_addon.py"
    manifest_file = src / "_chainner_addons" / "installed_manifest.json"
    spandrel_pkg = src / "_chainner_addons" / "spandrel_diff"
    assert entrypoint.is_file()
    assert (src / "_chainner_addons" / "sdcpp" / "nodes" / "load_model.py").is_file()
    assert (spandrel_pkg / "__init__.py").is_file()
    assert (spandrel_pkg / "models" / "kandinsky_imagesr_2_0_gguf.json").is_file()
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["installed_ids"] == ["sdcpp"]
    assert any(
        p.replace("/", "\\").lower() == "_chainner_addons\\spandrel_diff"
        for p in manifest["installed_paths"]
    )

    # Real import through the installed drop-in entrypoint in a fresh subprocess.
    chainner_src = next(
        (
            entry
            for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if entry and (Path(entry) / "api").is_dir()
        ),
        None,
    )
    if chainner_src is not None:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([chainner_src, str(src)])
        script = (
            "import importlib.util, sys; "
            f"sys.path.insert(0, {str(src / '_chainner_addons')!r}); "
            "import spandrel_diff as sd; "
            "assert len(sd.load_registry().cards) >= 26; "
            "import packages.chaiNNer_pytorch as p; "
            "spec = importlib.util.spec_from_file_location("
            f"'sdcpp_addon', {str(entrypoint)!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(mod); "
            "from api import registry; "
            "registry._refresh_nodes(); "
            "ids = sorted("
            "s for s in registry.nodes if s.startswith('chainner:sdcpp:')"
            "); "
            "expected = ['chainner:sdcpp:apply_lora', 'chainner:sdcpp:load_model', "
            "'chainner:sdcpp:process_image']; "
            "assert ids == expected, ids; "
            "assert [c.id for c in p.package.categories] == ['pytorch', 'sdcpp']"
        )
        check = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, check.stderr + check.stdout

    # Uninstall leaves zero addon artifacts and keeps upstream intact.
    uninstall = _run_installer("-Target", str(portable), "-Uninstall")
    assert uninstall.returncode == 0, uninstall.stderr + uninstall.stdout
    assert not entrypoint.exists()
    assert not (src / "_chainner_addons").exists()
    assert sentinel.read_text(encoding="utf-8") == before_text


def test_powershell_scripts_parse_cleanly() -> None:
    for script in (INSTALLER, MANAGER):
        cmd = (
            "$errors = $null; "
            "$null = [System.Management.Automation.Language.Parser]::ParseFile("
            f"{str(script)!r}, [ref]$null, [ref]$errors); "
            "if ($errors.Count -gt 0) { "
            "$errors | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{script.name}: {res.stderr + res.stdout}"


def test_installer_check_status_and_full_dry_run(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    _make_fake_portable(portable)

    before = _run_installer("-Target", str(portable), "-CheckStatus")
    assert before.returncode == 0, before.stderr + before.stdout
    status_before = json.loads(before.stdout)
    assert status_before["layout_kind"] == "portable"
    assert status_before["installed_ids"] == []

    dry = _run_installer(
        "-Target",
        str(portable),
        "-InstallPip",
        "-DownloadBinaries",
        "-SdCppBackend",
        "vulkan",
        "-SmokeTest",
        "-DryRun",
    )
    assert dry.returncode == 0, dry.stderr + dry.stdout
    assert "[DRY-RUN]" in dry.stdout
    assert "vulkan" in dry.stdout.lower()


def test_winforms_manager_builds_ui_in_check_only_mode(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    _make_fake_portable(portable)

    res = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-STA",
            "-File",
            str(MANAGER),
            "-Target",
            str(portable),
            "-CheckOnly",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "MANAGER_GUI_OK" in res.stdout


def test_installer_blocks_unmanaged_entrypoint_collision(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-portable"
    src = _make_fake_portable(portable)
    foreign = src / "packages" / "chaiNNer_pytorch" / "sdcpp_addon.py"
    foreign.write_text(
        "# user custom file - must not be overwritten\n", encoding="utf-8"
    )

    status = _run_installer("-Target", str(portable), "-CheckStatus")
    assert status.returncode == 0, status.stderr + status.stdout
    report = json.loads(status.stdout)
    assert report["compatibility"]["compatible"] is False
    assert any("sdcpp_addon.py" in b for b in report["compatibility"]["blockers"])

    attempt = _run_installer("-Target", str(portable))
    assert attempt.returncode != 0
    assert foreign.read_text(encoding="utf-8").startswith("# user custom file")


def test_installer_detects_missing_core_contracts(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-broken-fork"
    src = _make_fake_portable(portable)
    # Adding server.py triggers strict core contract checks.
    (src / "server.py").write_text("# mock server\n", encoding="utf-8")

    status = _run_installer("-Target", str(portable), "-CheckStatus")
    assert status.returncode == 0, status.stderr + status.stdout
    report = json.loads(status.stdout)
    assert report["compatibility"]["compatible"] is False
    assert any("SharedCache" in b for b in report["compatibility"]["blockers"])


def test_uninstall_refuses_to_delete_upstream_files(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-tampered"
    src = _make_fake_portable(portable)
    sentinel = src / "packages" / "chaiNNer_pytorch" / "__init__.py"
    before = sentinel.read_text(encoding="utf-8")

    ns = src / "_chainner_addons"
    ns.mkdir(parents=True)
    (ns / "installed_manifest.json").write_text(
        json.dumps(
            {
                "managed_by": "chaiNNer-C-Addons",
                "installed_ids": ["sdcpp"],
                "installed_paths": ["packages/chaiNNer_pytorch/__init__.py"],
            }
        ),
        encoding="utf-8",
    )

    res = _run_installer("-Target", str(portable), "-Uninstall")
    assert res.returncode != 0
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == before


def test_smoke_test_tolerates_python_stderr_warnings(tmp_path: Path) -> None:
    portable = tmp_path / "chaiNNer-C-stderr"
    src = _make_fake_portable(portable)
    # Emulates pip / python printing harmless warnings to stderr while exiting 0.
    wrapper_bat = tmp_path / "py_warn.cmd"
    wrapper_bat.write_text(
        "@echo off\r\n"
        "echo WARNING: simulated native stderr warning 1>&2\r\n"
        "echo SMOKE_CHILD_OK\r\n"
        "exit /b 0\r\n",
        encoding="utf-8",
    )

    res = _run_installer(
        "-Target",
        str(portable),
        "-PythonExe",
        str(wrapper_bat),
        "-SmokeTest",
        "-SkipSelfLog",
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "simulated native stderr warning" in (res.stdout + res.stderr)
    assert "SMOKE_CHILD_OK" in res.stdout
    assert (src / "_chainner_addons" / "installed_manifest.json").is_file()
