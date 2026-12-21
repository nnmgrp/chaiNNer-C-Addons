"""Bridge to the shared ``spandrel_diff`` package with graceful local fallback."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from sanic.log import logger

from .gguf_probe import ProbeKind, probe_model_path


@dataclass(frozen=True)
class ResolvedModelInfo:
    """Normalized resolution result consumed by ``load_model_node``."""

    kind: str  # "bundle" | "gguf" | "checkpoint" | "unknown"
    primary_path: Path
    root_dir: Path
    name: str
    architecture: str | None = None
    bundle_dir: Path | None = None
    vae_path: Path | None = None
    clip_l_path: Path | None = None
    t5_path: Path | None = None
    mmproj_path: Path | None = None
    card_id: str | None = None
    card_steps: int | None = None
    card_cfg: float | None = None
    card_sampler: str | None = None
    card_denoise_strength: float | None = None
    card_creativity: int | None = None
    card_input_mode: str | None = None
    missing_components: tuple[str, ...] = ()
    lifted_from: Path | None = None
    note: str | None = None


def _import_spandrel_diff() -> Any | None:
    """Import ``spandrel_diff`` from installed addons, Python path or sibling repo."""

    for module_name in ("_chainner_addons.spandrel_diff", "spandrel_diff"):
        try:
            return importlib.import_module(module_name)
        except ImportError:
            pass

    # Dev fallback: check sibling LazySD-Models/src beside chaiNNer-C-Addons.
    here = Path(__file__).resolve()
    for parent in here.parents[:6]:
        sibling_src = parent / "LazySD-Models" / "src"
        if (sibling_src / "spandrel_diff").is_dir():
            src_str = str(sibling_src)
            if src_str not in sys.path:
                sys.path.append(src_str)
            try:
                return importlib.import_module("spandrel_diff")
            except ImportError:
                pass
    return None


def _discover_auto_shared_dirs(target: Path, explicit: Path | None) -> list[Path]:
    dirs: list[Path] = []
    if explicit is not None and explicit.is_dir():
        dirs.append(explicit)

    # Check standard LazySD-UI / QuantFunc shared cache if present on disk.
    for candidate in (
        target.parent if target.is_dir() else target.parent.parent,
        Path(r"G:\QuantFunc-WebUI\models"),
    ):
        try:
            if candidate.is_dir() and candidate != target and candidate not in dirs:
                if any(
                    (candidate / sub).is_dir()
                    for sub in ("vae", "text_encoders", "llm", "mmproj", "clip")
                ):
                    dirs.append(candidate)
        except OSError:
            pass
    return dirs


def _looks_like_diffsynth_qwen_dir(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    transformer = directory / "transformer"
    text_encoder = directory / "text_encoder"
    if not transformer.is_dir() or not text_encoder.is_dir():
        return False
    has_dit = any(p.is_file() for p in transformer.glob("*.safetensors"))
    has_te = any(p.is_file() for p in text_encoder.glob("*.safetensors"))
    has_gguf = any(directory.glob("*.gguf")) or any(transformer.glob("*.gguf"))
    return has_dit and has_te and not has_gguf


def _infer_qwen_arch_from_dir(directory: Path, current_arch: str | None) -> str:
    low = (current_arch or "").lower()
    if low in ("qwen_image_2_1", "qwen_image"):
        return low
    text = f"{directory.name} {low}".lower()
    if "2.1" in text or "2_1" in text or "21" in text:
        return "qwen_image_2_1"
    return "qwen_image"


def _maybe_adapt_diffsynth_layout(
    target: Path, info: ResolvedModelInfo
) -> ResolvedModelInfo:
    """Keep DiffSynth safetensors Qwen folders out of the Kandinsky bundle path."""

    root = info.root_dir if info.root_dir.is_dir() else target
    if not _looks_like_diffsynth_qwen_dir(root):
        return info
    arch_low = (info.architecture or "").lower()
    name_low = f"{root.name} {info.name} {arch_low}".lower()
    if "kandinsky" in name_low:
        return info
    is_qwen_hint = "qwen" in name_low or (root / "processor").is_dir()
    if not is_qwen_hint:
        return info

    inferred_arch = _infer_qwen_arch_from_dir(root, info.architecture)
    dit_files = sorted(
        p for p in (root / "transformer").glob("*.safetensors") if p.is_file()
    )
    te_files = sorted(
        p for p in (root / "text_encoder").glob("*.safetensors") if p.is_file()
    )
    vae_files = (
        sorted(p for p in (root / "vae").glob("*.safetensors") if p.is_file())
        if (root / "vae").is_dir()
        else []
    )
    if not vae_files:
        vae_files = sorted(p for p in root.glob("*vae*.safetensors") if p.is_file())
    primary = dit_files[0]
    return ResolvedModelInfo(
        kind="checkpoint",
        primary_path=primary,
        root_dir=root,
        name=info.name or root.name,
        architecture=inferred_arch,
        bundle_dir=None,
        vae_path=info.vae_path or (vae_files[0] if vae_files else None),
        clip_l_path=info.clip_l_path,
        t5_path=info.t5_path or te_files[0],
        mmproj_path=info.mmproj_path,
        card_id=info.card_id,
        card_steps=info.card_steps,
        card_cfg=info.card_cfg,
        card_sampler=info.card_sampler,
        card_denoise_strength=info.card_denoise_strength,
        card_creativity=info.card_creativity,
        card_input_mode=info.card_input_mode,
        missing_components=(),
        lifted_from=info.lifted_from,
        note=info.note,
    )


def resolve_diffusion_model(
    path: str | Path,
    *,
    shared_dir: Path | None = None,
    extra_shared_dirs: Iterable[Path] = (),
    vae_override: Path | None = None,
    clip_l_override: Path | None = None,
    t5_override: Path | None = None,
    mmproj_override: Path | None = None,
) -> ResolvedModelInfo:
    """Resolve a local model directory or file using ``spandrel_diff``."""

    target = Path(path)
    sd = _import_spandrel_diff()
    if sd is not None:
        shared_list = _discover_auto_shared_dirs(target, shared_dir)
        for extra in extra_shared_dirs:
            if extra.is_dir() and extra not in shared_list:
                shared_list.append(extra)

        resolved = sd.resolve_model(
            target,
            shared_dirs=shared_list,
            vae_override=vae_override,
            clip_l_override=clip_l_override,
            t5_or_llm_override=t5_override,
            mmproj_override=mmproj_override,
        )
        layout_val = str(resolved.layout.value)
        if layout_val == "unknown":
            return ResolvedModelInfo(
                kind="unknown",
                primary_path=resolved.primary_path,
                root_dir=resolved.root_dir,
                name=resolved.name,
                lifted_from=resolved.lifted_from,
                note=resolved.note,
            )
        if layout_val == "diffusers_bundle":
            kind = "bundle"
        elif resolved.primary_path.suffix.lower() == ".gguf":
            kind = "gguf"
        else:
            kind = "checkpoint"

        card = resolved.card
        defaults = resolved.defaults
        missing_desc = tuple(item.describe() for item in resolved.missing_components)

        if resolved.lifted_from is not None:
            logger.info(
                "spandrel_diff: auto-lifted subfolder %s -> %s",
                resolved.lifted_from,
                resolved.root_dir,
            )
        if card is not None:
            logger.info(
                "spandrel_diff: matched card `%s` (%s) arch=%s",
                card.id,
                card.name,
                resolved.architecture or card.target_architecture,
            )
        if missing_desc:
            logger.warning(
                "spandrel_diff: missing declared components for %s: %s",
                resolved.name,
                "; ".join(missing_desc),
            )

        return _maybe_adapt_diffsynth_layout(
            target,
            ResolvedModelInfo(
                kind=kind,
                primary_path=resolved.primary_path,
                root_dir=resolved.root_dir,
                name=resolved.name,
                architecture=resolved.architecture,
                bundle_dir=resolved.bundle_dir,
                vae_path=resolved.components.vae,
                clip_l_path=resolved.components.clip_l,
                t5_path=resolved.components.t5_or_llm,
                mmproj_path=resolved.components.mmproj,
                card_id=card.id if card is not None else None,
                card_steps=defaults.steps,
                card_cfg=defaults.cfg,
                card_sampler=defaults.sampler,
                card_denoise_strength=defaults.denoise_strength,
                card_creativity=defaults.creativity,
                card_input_mode=(
                    defaults.input_mode.value
                    if defaults.input_mode.value != "auto"
                    else None
                ),
                missing_components=missing_desc,
                lifted_from=resolved.lifted_from,
                note=resolved.note,
            ),
        )

    # Fallback when spandrel_diff is not installed in an isolated test context.
    probe = probe_model_path(target)
    if probe.kind == ProbeKind.UNKNOWN:
        return _maybe_adapt_diffsynth_layout(
            target,
            ResolvedModelInfo(
                kind="unknown",
                primary_path=probe.path,
                root_dir=target if target.is_dir() else target.parent,
                name=target.name if target.is_dir() else target.stem,
                note=probe.note,
            ),
        )
    if probe.kind == ProbeKind.BUNDLE:
        return _maybe_adapt_diffsynth_layout(
            target,
            ResolvedModelInfo(
                kind="bundle",
                primary_path=target,
                root_dir=target,
                name=target.name,
                architecture=probe.architecture,
                bundle_dir=target,
            ),
        )
    return _maybe_adapt_diffsynth_layout(
        target,
        ResolvedModelInfo(
            kind="gguf" if probe.kind == ProbeKind.GGUF else "checkpoint",
            primary_path=probe.path,
            root_dir=target if target.is_dir() else target.parent,
            name=target.name if target.is_dir() else target.stem,
            architecture=probe.architecture,
            vae_path=vae_override if vae_override is not None else probe.vae_path,
            clip_l_path=(
                clip_l_override if clip_l_override is not None else probe.clip_l_path
            ),
            t5_path=t5_override if t5_override is not None else probe.t5_path,
            mmproj_path=(
                mmproj_override if mmproj_override is not None else probe.mmproj_path
            ),
        ),
    )
