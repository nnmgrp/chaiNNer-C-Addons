from __future__ import annotations

from typing import Callable

import _sdcpp_addon as sdcpp_plugin  # noqa: F401  (registers the package)
import _sdcpp_addon.nodes.apply_lora  # noqa: F401
import _sdcpp_addon.nodes.load_model  # noqa: F401
import _sdcpp_addon.nodes.process_image as process_image_module
import pytest
from _sdcpp_addon.core.types import DiffusionModelSpec
from _sdcpp_addon.nodes.inputs import DiffusionModelInput, DiffusionModelOutput
from _sdcpp_addon.nodes.process_image import make_backend_input
from api import registry

NODE_IDS = (
    "chainner:sdcpp:load_model",
    "chainner:sdcpp:apply_lora",
    "chainner:sdcpp:process_image",
)


@pytest.fixture(scope="module", autouse=True)
def refresh_registry() -> None:
    registry._refresh_nodes()


@pytest.mark.parametrize("schema_id", NODE_IDS)
def test_all_nodes_are_registered(schema_id: str) -> None:
    node = registry.get_node(schema_id)
    assert node.schema_id == schema_id


def test_package_and_category_ids_match_schema_prefix() -> None:
    # server.package_of() maps "chainner:sdcpp:*" by category id.
    assert sdcpp_plugin.package.id == "sdcpp"
    assert sdcpp_plugin.category.id == "sdcpp"
    assert sdcpp_plugin.category.name == "SD.cpp"


def test_model_wire_types_are_navi_typed(
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    load_node = registry.get_node("chainner:sdcpp:load_model")
    process_node = registry.get_node("chainner:sdcpp:process_image")

    output = load_node.outputs[0]
    assert isinstance(output, DiffusionModelOutput)
    assert output.output_type == "DiffusionModel"
    assert output.associated_type is DiffusionModelSpec

    model_input = process_node.inputs[1]
    assert isinstance(model_input, DiffusionModelInput)
    assert model_input.input_type == "DiffusionModel"
    assert model_input.associated_type is DiffusionModelSpec

    model = make_model("flux")
    assert model_input.enforce(model) is model
    with pytest.raises(AssertionError):
        model_input.enforce(object())


def test_model_input_declares_its_navi_type() -> None:
    process_node = registry.get_node("chainner:sdcpp:process_image")
    model_input = process_node.inputs[1]

    # Without this the editor cannot parse "DiffusionModel" (it is not part of
    # the types compiled into the frontend).
    assert isinstance(model_input, DiffusionModelInput)
    assert model_input.type_definitions == "struct DiffusionModel;"


def test_load_model_defaults_to_directory_and_exposes_all_outputs() -> None:
    load_node = registry.get_node("chainner:sdcpp:load_model")
    by_label = {item.label: item for item in load_node.inputs}

    for label in ("Model Directory", "Model File"):
        item = by_label[label]
        assert item.optional is True, f"{label} must be optional when hidden"
        assert item.enforce_(None) is None

    assert not by_label["Manual Component Overrides"].default
    assert "Shared Models / Encoders Dir (optional)" in by_label
    assert "MMProj / Vision Encoder (optional override)" in by_label
    assert [out.label for out in load_node.outputs] == [
        "Model",
        "Directory",
        "Name",
        "Architecture",
    ]


def test_apply_lora_exposes_stacked_outputs() -> None:
    lora_node = registry.get_node("chainner:sdcpp:apply_lora")
    assert [out.label for out in lora_node.outputs] == [
        "Model",
        "Directory",
        "Name",
    ]


def test_process_output_scales_with_scale_input() -> None:
    process_node = registry.get_node("chainner:sdcpp:process_image")
    by_label = {item.label: item for item in process_node.inputs}

    assert process_node.node_context is True
    assert process_node.inputs[3].label == "Scale"
    assert "Preset" in by_label
    assert by_label["Preset"].default == "model_card"
    assert "Prompt Preset" in by_label
    assert by_label["Prompt Preset"].default == "custom"
    assert "DetailScale-SR (Qwen 2.1)" in by_label
    assert by_label["DetailScale-SR (Qwen 2.1)"].default == "off"
    for label in (
        "DetailScale Positive (.safetensors)",
        "DetailScale Negative (CFG > 1, optional)",
    ):
        assert label in by_label
        assert by_label[label].optional is True
        assert by_label[label].enforce_(None) is None
    assert process_node.outputs[0].channels == 3
    output_type = str(process_node.outputs[0].output_type)
    assert "Input0.width * Input3" in output_type
    assert "Input0.height * Input3" in output_type


def test_backend_hides_sdcpp_without_v2_dll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_image_module, "HAS_SDCPP_V2", False)

    backend = make_backend_input()
    values = {option["value"] for option in backend.options}

    assert values == {"auto", "pytorch"}
    assert "sdcpp" not in values


def test_backend_shows_sdcpp_with_v2_dll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_image_module, "HAS_SDCPP_V2", True)

    backend = make_backend_input()
    values = {option["value"] for option in backend.options}

    assert values == {"auto", "sdcpp", "pytorch"}


def test_registered_backend_matches_environment() -> None:
    process_node = registry.get_node("chainner:sdcpp:process_image")
    backend = next(item for item in process_node.inputs if item.label == "Backend")
    values = {option["value"] for option in backend.options}
    if process_image_module.HAS_SDCPP_V2:
        assert "sdcpp" in values
    else:
        assert "sdcpp" not in values


def test_backend_hides_diffsynth_without_vendor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_image_module, "HAS_SDCPP_V2", True)
    monkeypatch.setattr(process_image_module, "HAS_DIFFSYNTH", False)
    monkeypatch.setattr(process_image_module, "HAS_PYTORCH", True)

    values = {option["value"] for option in make_backend_input().options}
    assert "diffsynth" not in values
    assert values == {"auto", "sdcpp", "pytorch"}


def test_backend_shows_diffsynth_with_vendor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_image_module, "HAS_SDCPP_V2", True)
    monkeypatch.setattr(process_image_module, "HAS_DIFFSYNTH", True)
    monkeypatch.setattr(process_image_module, "HAS_PYTORCH", True)

    values = {option["value"] for option in make_backend_input().options}
    assert values == {"auto", "sdcpp", "diffsynth", "pytorch"}


def test_diffsynth_inputs_are_appended_after_sd_cpp_indices() -> None:
    process_node = registry.get_node("chainner:sdcpp:process_image")
    # Inputs [0..18] keep their historical meaning; DiffSynth controls come last.
    assert process_node.inputs[0].label == "Image"
    assert process_node.inputs[1].label == "Model"
    assert process_node.inputs[2].label == "Backend"
    assert process_node.inputs[3].label == "Scale"
    labels = [item.label for item in process_node.inputs]
    assert "Precision (DiffSynth)" in labels
    assert "KV Cache (DiffSynth)" in labels
    assert "VRAM Limit GB (DiffSynth, 0 = Auto)" in labels
    # The DiffSynth controls are the final three inputs.
    assert labels[-3:] == [
        "Precision (DiffSynth)",
        "KV Cache (DiffSynth)",
        "VRAM Limit GB (DiffSynth, 0 = Auto)",
    ]
