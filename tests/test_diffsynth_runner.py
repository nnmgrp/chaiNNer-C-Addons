from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import torch
from _diffsynth_addon import vendor_loader
from _diffsynth_addon.core import runner_diffsynth as rd
from _generative_core.core import availability
from _generative_core.core.router import choose_backend
from _generative_core.core.spandrel_bridge import resolve_diffusion_model
from _generative_core.core.types import (
    BackendMode,
    DetailScalePreset,
    DiffSynthPrecision,
    DiffusionModelSpec,
    GenerationParams,
    LoraSpec,
    ModelSourceKind,
)
from PIL import Image


def _make_model_dir(
    tmp_path: Path,
    *,
    arch: str = "qwen_image_2_1",
    sharded: bool = False,
    with_model_index: bool = False,
) -> DiffusionModelSpec:
    model_dir = tmp_path / "Qwen-Image-2.1"
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "text_encoder").mkdir(parents=True)
    (model_dir / "vae").mkdir(parents=True)
    (model_dir / "processor").mkdir(parents=True)
    if with_model_index:
        (model_dir / "model_index.json").write_text(
            '{"_class_name": "QwenImage21Pipeline"}', encoding="utf-8"
        )
    if sharded:
        for idx in (1, 2):
            (
                model_dir
                / "transformer"
                / f"diffusion_pytorch_model-{idx:05d}-of-00002.safetensors"
            ).write_bytes(b"dit")
            (
                model_dir / "text_encoder" / f"model-{idx:05d}-of-00002.safetensors"
            ).write_bytes(b"te")
        primary = (
            model_dir
            / "transformer"
            / "diffusion_pytorch_model-00001-of-00002.safetensors"
        )
    else:
        primary = model_dir / "transformer" / "diffusion_pytorch_model.safetensors"
        primary.write_bytes(b"dit")
        (model_dir / "text_encoder" / "model.safetensors").write_bytes(b"te")
    (model_dir / "vae" / "vae.safetensors").write_bytes(b"vae")
    (model_dir / "processor" / "tokenizer.json").write_text("{}", encoding="utf-8")
    return DiffusionModelSpec(
        source_kind=ModelSourceKind.MODEL_DIR,
        model_path=primary,
        architecture=arch,
        model_dir=model_dir,
        model_name="Qwen-Image-2.1",
    )


class _FakePipe:
    def __init__(self, result: Image.Image) -> None:
        self.result = result
        self.loaded_loras: list[tuple[object, float]] = []
        self.cleared = False
        self.unloaded = False
        self.call_kwargs: dict[str, object] = {}
        self.dit = object()

    def load_lora(self, dit: object, model_config: object, alpha: float) -> None:
        self.loaded_loras.append((model_config, float(alpha)))

    def clear_lora(self) -> None:
        self.cleared = True

    def load_models_to_device(self, devices: list[object]) -> None:
        self.unloaded = True

    def __call__(self, **kwargs: object) -> Image.Image:
        self.call_kwargs = dict(kwargs)
        pbar = kwargs.get("progress_bar_cmd")
        steps = int(kwargs.get("num_inference_steps", 2))
        if callable(pbar):
            for _ in pbar(range(steps)):
                pass
        return self.result


class _FakeTemplate:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, pipe: _FakePipe, **kwargs: object) -> Image.Image:
        self.calls.append(dict(kwargs))
        call_kw = {
            k: v
            for k, v in kwargs.items()
            if k not in ("template_inputs", "negative_template_inputs")
        }
        call_kw["template_kv_cache"] = {"block_0": (torch.zeros(1), torch.zeros(1))}
        return pipe(**call_kw)


def _install_fake_diffsynth(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pipe: _FakePipe,
    template: _FakeTemplate | None = None,
) -> dict[str, object]:
    calls: dict[str, object] = {"from_pretrained": [], "template": []}

    class ModelConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = dict(kwargs)
            self.path = kwargs.get("path")
            self.offload_dtype = kwargs.get("offload_dtype")
            self.onload_dtype = kwargs.get("onload_dtype")
            self.preparing_dtype = kwargs.get("preparing_dtype")
            self.computation_dtype = kwargs.get("computation_dtype")

    class QwenImage21Pipeline:
        @staticmethod
        def from_pretrained(**kwargs: object) -> _FakePipe:
            calls["from_pretrained"].append(kwargs)
            return pipe

    class TemplatePipeline:
        @staticmethod
        def from_pretrained(**kwargs: object) -> _FakeTemplate:
            calls["template"].append(kwargs)
            assert template is not None
            return template

    root_mod = types.ModuleType("diffsynth")
    core_mod = types.ModuleType("diffsynth.core")
    core_mod.ModelConfig = ModelConfig  # type: ignore[attr-defined]
    pipelines_pkg = types.ModuleType("diffsynth.pipelines")
    qwen_mod = types.ModuleType("diffsynth.pipelines.qwen_image_21")
    qwen_mod.QwenImage21Pipeline = QwenImage21Pipeline  # type: ignore[attr-defined]
    diff_pkg = types.ModuleType("diffsynth.diffusion")
    tmpl_mod = types.ModuleType("diffsynth.diffusion.template")
    tmpl_mod.TemplatePipeline = TemplatePipeline  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "diffsynth", root_mod)
    monkeypatch.setitem(sys.modules, "diffsynth.core", core_mod)
    monkeypatch.setitem(sys.modules, "diffsynth.pipelines", pipelines_pkg)
    monkeypatch.setitem(sys.modules, "diffsynth.pipelines.qwen_image_21", qwen_mod)
    monkeypatch.setitem(sys.modules, "diffsynth.diffusion", diff_pkg)
    monkeypatch.setitem(sys.modules, "diffsynth.diffusion.template", tmpl_mod)
    return calls


@pytest.fixture(autouse=True)
def _stub_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_settings = types.SimpleNamespace(device="cpu")
    monkeypatch.setattr(rd, "pytorch_settings", lambda ctx: (fake_settings, False))
    monkeypatch.setattr(rd, "release_sd_contexts", lambda node_id: None)


# ------------------------------------------------------- vendor & availability


def test_has_diffsynth_false_without_vendor() -> None:
    assert vendor_loader.has_diffsynth() is False
    assert availability.has_diffsynth() is False


def test_vendor_loader_appends_to_end_of_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vendor = tmp_path / "_vendor"
    pkg = vendor / "diffsynth"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(vendor_loader, "_VENDOR_DIR", vendor)
    monkeypatch.setattr(vendor_loader, "_DIFFSYNTH_PKG", pkg)

    before = list(sys.path)
    assert vendor_loader.activate() is True
    assert sys.path[-1] == str(vendor)
    assert sys.path[0] == before[0]
    assert str(vendor) not in before


# ------------------------------------------------------------------------ dtypes


def test_compute_dtypes_bf16() -> None:
    dtypes = rd.compute_dtypes(
        GenerationParams(diffsynth_precision=DiffSynthPrecision.BF16)
    )
    assert dtypes.computation == torch.bfloat16
    assert dtypes.offload == torch.bfloat16


def test_fp8_storage_never_computes_in_fp8() -> None:
    dtypes = rd.compute_dtypes(
        GenerationParams(diffsynth_precision=DiffSynthPrecision.FP8_STORAGE)
    )
    assert dtypes.computation == torch.bfloat16
    assert dtypes.offload == torch.float8_e4m3fn
    assert dtypes.onload == torch.float8_e4m3fn
    assert dtypes.preparing == torch.float8_e4m3fn


def test_auto_vram_limit_reserves_headroom() -> None:
    assert rd.auto_vram_limit(GenerationParams(), 16.0) == 11.5
    assert rd.auto_vram_limit(GenerationParams(), 16.0, has_template=True) == 10.5
    assert rd.auto_vram_limit(GenerationParams(diffsynth_vram_limit=8.0), 16.0) == 8.0
    assert rd.auto_vram_limit(GenerationParams(), 0.0) == 0.0


def test_align32() -> None:
    assert rd.align32(1) == 32
    assert rd.align32(100) == 128
    assert rd.align32(256) == 256


# -------------------------------------------------------------------- components


def test_resolve_components_single_and_sharded(tmp_path: Path) -> None:
    single = _make_model_dir(tmp_path / "single")
    comps = rd.resolve_components(single)
    assert len(comps.dit) == 1
    assert comps.dit[0].name == "diffusion_pytorch_model.safetensors"
    assert comps.text_encoder[0].name == "model.safetensors"
    assert comps.vae[0].name == "vae.safetensors"
    assert comps.processor.name == "processor"

    sharded = _make_model_dir(tmp_path / "sharded", sharded=True)
    s_comps = rd.resolve_components(sharded)
    assert [p.name for p in s_comps.dit] == [
        "diffusion_pytorch_model-00001-of-00002.safetensors",
        "diffusion_pytorch_model-00002-of-00002.safetensors",
    ]
    assert [p.name for p in s_comps.text_encoder] == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]


def test_resolve_components_rejects_gguf(tmp_path: Path) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    model = DiffusionModelSpec(
        source_kind=ModelSourceKind.FILE,
        model_path=gguf,
        architecture="qwen_image_2_1",
    )
    with pytest.raises(ValueError, match="gguf"):
        rd.resolve_components(model)


def test_resolve_components_requires_local_processor(tmp_path: Path) -> None:
    model = _make_model_dir(tmp_path)
    (model.model_dir / "processor" / "tokenizer.json").unlink()  # type: ignore[operator]
    with pytest.raises(ValueError, match="процессор/токенизатор"):
        rd.resolve_components(model)


def test_spandrel_bridge_recognizes_diffsynth_qwen_folder(tmp_path: Path) -> None:
    spec = _make_model_dir(tmp_path, with_model_index=True)
    info = resolve_diffusion_model(spec.model_dir)  # type: ignore[arg-type]
    assert info.kind == "checkpoint"
    assert info.bundle_dir is None
    assert info.architecture == "qwen_image_2_1"
    assert info.primary_path.parent.name == "transformer"


def test_resolve_components_finds_root_vae_safetensors(tmp_path: Path) -> None:
    spec = _make_model_dir(tmp_path)
    (spec.model_dir / "vae" / "vae.safetensors").unlink()  # type: ignore[operator]
    root_vae = spec.model_dir / "qwen_image_2.1_vae_bf16.safetensors"  # type: ignore[operator]
    root_vae.write_bytes(b"vae-root")
    comps = rd.resolve_components(spec)
    assert comps.vae == (root_vae,)


# --------------------------------------------------------------------------- run


def test_run_uses_real_qwen_pipeline_contract_zero_modelscope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model_dir(tmp_path, sharded=True)
    result = Image.new("RGB", (32, 32))
    pipe = _FakePipe(result)
    calls = _install_fake_diffsynth(monkeypatch, pipe=pipe)
    ctx = _FakeContext()

    out = rd.run_diffsynth(
        ctx,
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(scale=1, steps=3, cfg_scale=2.0, prompt="restore"),
        total_vram_gb=16.0,
    )

    assert os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] == "True"
    fpk = calls["from_pretrained"][0]
    assert fpk["torch_dtype"] == torch.bfloat16
    assert fpk["vram_limit"] == 11.5
    assert fpk["processor_config"].path == str(model.model_dir / "processor")  # type: ignore[operator]
    dit_cfg, te_cfg, vae_cfg = fpk["model_configs"]
    assert isinstance(dit_cfg.path, list) and len(dit_cfg.path) == 2
    assert isinstance(te_cfg.path, list) and len(te_cfg.path) == 2
    assert isinstance(vae_cfg.path, str)
    assert isinstance(pipe.call_kwargs["edit_image"], Image.Image)
    assert ctx.progress[-1] == 1.0
    assert out.shape == (16, 16, 3)


def test_run_fp8_storage_keeps_bf16_compute_on_model_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model_dir(tmp_path)
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    calls = _install_fake_diffsynth(monkeypatch, pipe=pipe)

    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(
            scale=1,
            steps=2,
            cfg_scale=1.0,
            diffsynth_precision=DiffSynthPrecision.FP8_STORAGE,
        ),
        total_vram_gb=16.0,
    )
    fpk = calls["from_pretrained"][0]
    assert fpk["torch_dtype"] == torch.bfloat16
    for mc in fpk["model_configs"]:
        assert mc.offload_dtype == torch.float8_e4m3fn
        assert mc.onload_dtype == torch.float8_e4m3fn
        assert mc.preparing_dtype == torch.float8_e4m3fn
        assert mc.computation_dtype == torch.bfloat16


def test_run_applies_and_clears_lora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model_dir(tmp_path)
    lora = tmp_path / "style.safetensors"
    lora.write_bytes(b"lora")
    model = model.with_lora(LoraSpec(path=lora, strength=0.5))
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    _install_fake_diffsynth(monkeypatch, pipe=pipe)

    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(scale=1, steps=2, cfg_scale=1.0),
        total_vram_gb=16.0,
    )
    assert pipe.loaded_loras and pipe.loaded_loras[0][1] == 0.5
    assert pipe.cleared is True
    assert pipe.unloaded is True


def test_run_template_detailscale_invokes_template_and_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import weakref

    model = _make_model_dir(tmp_path)
    tmpl_dir = tmp_path / "Qwen-Image-2.1" / "Template-DetailScale"
    tmpl_dir.mkdir()
    (tmpl_dir / "model.py").write_text("", encoding="utf-8")
    (tmpl_dir / "model.safetensors").write_bytes(b"t")
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    calls = _install_fake_diffsynth(monkeypatch, pipe=pipe)

    created: list[_FakeTemplate] = []

    def _template_factory(path: Path, dtypes: rd.Dtypes, device: str) -> _FakeTemplate:
        tmpl = _FakeTemplate()
        created.append(tmpl)
        return tmpl

    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(
            scale=1, steps=2, cfg_scale=2.0, detail_scale_preset=DetailScalePreset.SHARP
        ),
        total_vram_gb=16.0,
        template_factory=_template_factory,
    )
    assert calls["from_pretrained"][0]["vram_limit"] == 10.5
    assert len(created) == 1
    assert created[0].calls[0]["template_inputs"] == [{"scale": 0.9}]
    assert created[0].calls[0]["negative_template_inputs"] == [
        {"scale": pytest.approx(0.1)}
    ]
    assert "template_kv_cache" in pipe.call_kwargs

    # With CFG <= 1.0 negative_template_inputs is empty.
    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(
            scale=1, steps=2, cfg_scale=1.0, detail_scale_preset=DetailScalePreset.SOFT
        ),
        total_vram_gb=16.0,
        template_factory=_template_factory,
    )
    assert created[1].calls[0]["template_inputs"] == [{"scale": 0.1}]
    assert created[1].calls[0]["negative_template_inputs"] == []
    ref = weakref.ref(created[0])
    created.clear()
    gc.collect()
    assert ref() is None


def test_run_rejects_gguf_before_loading(tmp_path: Path) -> None:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    model = DiffusionModelSpec(
        source_kind=ModelSourceKind.FILE, model_path=gguf, architecture="qwen_image"
    )
    with pytest.raises(ValueError, match="gguf"):
        rd.run_diffsynth(
            _FakeContext(),
            model,
            np.zeros((8, 8, 3), dtype=np.float32),
            GenerationParams(),
        )


# ------------------------------------------------------------------ router / fallback


def test_router_auto_prefers_diffsynth_for_safetensors(
    tmp_path: Path,
) -> None:
    model = _make_model_dir(tmp_path)
    assert (
        choose_backend(model, BackendMode.AUTO, has_sdcpp=False, has_diffsynth=True)
        == BackendMode.DIFFSYNTH
    )


def test_router_explicit_diffsynth_rejects_gguf(tmp_path: Path) -> None:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    model = DiffusionModelSpec(
        source_kind=ModelSourceKind.FILE, model_path=gguf, architecture="qwen_image_2_1"
    )
    with pytest.raises(ValueError, match="GGUF"):
        choose_backend(model, BackendMode.DIFFSYNTH, has_sdcpp=True, has_diffsynth=True)


def test_router_diffsynth_unavailable_is_clear(tmp_path: Path) -> None:
    model = _make_model_dir(tmp_path)
    with pytest.raises(ValueError, match="DiffSynth"):
        choose_backend(
            model, BackendMode.DIFFSYNTH, has_sdcpp=True, has_diffsynth=False
        )


class _FakeContext:
    node_id = "diffsynth-test"

    def __init__(self) -> None:
        self.progress: list[float] = []
        self._aborted = False

    @property
    def aborted(self) -> bool:
        return self._aborted

    def suspend(self) -> None:
        return None

    def set_progress(self, value: float) -> None:
        self.progress.append(float(value))

    def add_cleanup(self, fn: Callable[[], None], after: str = "chain") -> None:
        return None


# ------------------------------------------------------------------ detail scale


def _make_template_dir(parent: Path, name: str = "Template-DetailScale") -> Path:
    folder = parent / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.py").write_text("", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"t")
    return folder


def test_detailscale_preset_without_template_dir_is_not_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preset without a Template-DetailScale folder must not be silently lost.

    The template is simply skipped (and the VRAM budget stays at the
    non-template value), but the run must not pretend the preset was applied.
    """

    model = _make_model_dir(tmp_path)  # no Template-DetailScale folder
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    calls = _install_fake_diffsynth(monkeypatch, pipe=pipe)
    created: list[_FakeTemplate] = []

    def _template_factory(path: Path, dtypes: rd.Dtypes, device: str) -> _FakeTemplate:
        tmpl = _FakeTemplate()
        created.append(tmpl)
        return tmpl

    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(
            scale=1, steps=2, cfg_scale=2.0, detail_scale_preset=DetailScalePreset.SHARP
        ),
        total_vram_gb=16.0,
        template_factory=_template_factory,
    )

    assert created == []
    assert calls["from_pretrained"][0]["vram_limit"] == 11.5
    assert "template_inputs" not in pipe.call_kwargs


def test_detailscale_custom_file_inside_a_template_folder_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model_dir(tmp_path)
    template_dir = _make_template_dir(model.model_dir)  # type: ignore[arg-type]
    custom = template_dir / "detailscale_s90_f16.safetensors"
    custom.write_bytes(b"custom")
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    _install_fake_diffsynth(monkeypatch, pipe=pipe)

    created: list[_FakeTemplate] = []

    def _template_factory(path: Path, dtypes: rd.Dtypes, device: str) -> _FakeTemplate:
        tmpl = _FakeTemplate()
        created.append(tmpl)
        return tmpl

    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(
            scale=1,
            steps=2,
            cfg_scale=2.0,
            detail_scale_preset=DetailScalePreset.CUSTOM,
            detail_scale_path=custom,
        ),
        total_vram_gb=16.0,
        template_factory=_template_factory,
    )

    assert len(created) == 1
    # The strength is derived from the file name (detailscale_s90_...).
    assert created[0].calls[0]["template_inputs"] == [{"scale": 0.9}]


def test_detailscale_custom_file_outside_a_template_folder_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model_dir(tmp_path)
    _make_template_dir(model.model_dir)  # type: ignore[arg-type]
    custom = tmp_path / "custom.safetensors"
    custom.write_bytes(b"custom")
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    _install_fake_diffsynth(monkeypatch, pipe=pipe)

    created: list[_FakeTemplate] = []

    def _template_factory(path: Path, dtypes: rd.Dtypes, device: str) -> _FakeTemplate:
        tmpl = _FakeTemplate()
        created.append(tmpl)
        return tmpl

    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(
            scale=1,
            steps=2,
            cfg_scale=2.0,
            detail_scale_preset=DetailScalePreset.CUSTOM,
            detail_scale_path=custom,
        ),
        total_vram_gb=16.0,
        template_factory=_template_factory,
    )

    assert len(created) == 1
    # Unknown file name -> balanced default.
    assert created[0].calls[0]["template_inputs"] == [{"scale": 0.5}]


# -------------------------------------------------------------------------- seed


def test_negative_seed_is_randomised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model_dir(tmp_path)
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    _install_fake_diffsynth(monkeypatch, pipe=pipe)
    monkeypatch.setattr(rd.random, "randrange", lambda a, b: 12345)

    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(scale=1, steps=2, cfg_scale=1.0, seed=-1),
        total_vram_gb=16.0,
    )
    assert pipe.call_kwargs["seed"] == 12345

    pipe2 = _FakePipe(Image.new("RGB", (32, 32)))
    _install_fake_diffsynth(monkeypatch, pipe=pipe2)
    rd.run_diffsynth(
        _FakeContext(),
        model,
        np.zeros((16, 16, 3), dtype=np.float32),
        GenerationParams(scale=1, steps=2, cfg_scale=1.0, seed=42),
        total_vram_gb=16.0,
    )
    assert pipe2.call_kwargs["seed"] == 42


# -------------------------------------------------------------------------- lora


def test_gguf_lora_is_rejected_by_the_diffsynth_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model_dir(tmp_path)
    lora = tmp_path / "style.gguf"
    lora.write_bytes(b"GGUF")
    model = model.with_lora(LoraSpec(path=lora, strength=1.0))
    pipe = _FakePipe(Image.new("RGB", (32, 32)))
    _install_fake_diffsynth(monkeypatch, pipe=pipe)

    with pytest.raises(ValueError, match="safetensors"):
        rd.run_diffsynth(
            _FakeContext(),
            model,
            np.zeros((16, 16, 3), dtype=np.float32),
            GenerationParams(scale=1, steps=2, cfg_scale=1.0),
            total_vram_gb=16.0,
        )
    assert pipe.loaded_loras == []
