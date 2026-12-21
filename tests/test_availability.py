from __future__ import annotations

from pathlib import Path

import pytest
from _generative_core.core import availability


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return path


def test_detect_pytorch_finds_the_installed_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installed layout puts the runner at ``<ns>/sdcpp/core/runner_pytorch.py``.

    ``install.ps1`` copies the *contents* of ``_sdcpp_addon`` into
    ``_chainner_addons/sdcpp``, so probing only ``sdcpp/_sdcpp_addon/...`` hides
    the PyTorch backend option in the Process Image node forever.
    """

    namespace = tmp_path / "_chainner_addons"
    _touch(namespace / "sdcpp" / "core" / "runner_pytorch.py")
    monkeypatch.setattr(availability, "_candidate_roots", lambda: [namespace])

    assert availability.detect_pytorch() is True


def test_detect_pytorch_finds_the_development_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    addons = tmp_path / "addons"
    _touch(addons / "sdcpp" / "_sdcpp_addon" / "core" / "runner_pytorch.py")
    monkeypatch.setattr(availability, "_candidate_roots", lambda: [addons])

    assert availability.detect_pytorch() is True


def test_detect_pytorch_is_false_without_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = tmp_path / "_chainner_addons"
    (namespace / "sdcpp" / "core").mkdir(parents=True)
    monkeypatch.setattr(availability, "_candidate_roots", lambda: [namespace])

    assert availability.detect_pytorch() is False


def test_has_diffsynth_finds_the_installed_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = tmp_path / "_chainner_addons"
    _touch(namespace / "diffsynth" / "core" / "runner_diffsynth.py")
    _touch(namespace / "diffsynth" / "_vendor" / "diffsynth" / "__init__.py")
    _touch(
        namespace
        / "diffsynth"
        / "_vendor"
        / "diffsynth"
        / "pipelines"
        / "qwen_image_21.py"
    )
    monkeypatch.setattr(availability, "_candidate_roots", lambda: [namespace])

    assert availability.has_diffsynth() is True


def test_has_diffsynth_is_false_without_the_vendor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = tmp_path / "_chainner_addons"
    _touch(namespace / "diffsynth" / "core" / "runner_diffsynth.py")
    monkeypatch.setattr(availability, "_candidate_roots", lambda: [namespace])

    assert availability.has_diffsynth() is False
