"""Node 2: append a LoRA adapter without mutating the input model."""

from __future__ import annotations

from pathlib import Path

from nodes.properties.inputs import BoolInput, FileInput, SliderInput
from nodes.properties.outputs import DirectoryOutput, TextOutput

from .. import nodes_group
from ..core.lora import add_lora
from ..core.types import DiffusionModelSpec
from .inputs import DiffusionModelInput, DiffusionModelOutput


@nodes_group.register(
    schema_id="chainner:sdcpp:apply_lora",
    name="Apply LoRA (SD.cpp)",
    description=[
        "Appends a LoRA adapter (including SR / detailer LoRAs such as "
        "Qwen-Image-2.1-SR sr_lora.safetensors) to the model's immutable "
        "adapter stack.",
        "Chain several Apply LoRA nodes: Load Model -> Apply LoRA -> Apply LoRA -> "
        "Process Image. A zero Strength is skipped instead of being passed to "
        "sd_opt_set_loras.",
        "Forwards Model, Directory and Name outputs so chains remain compatible "
        "with downstream Save Image / naming nodes.",
        "SD.cpp applies LoRAs during generation, so the context cache is not "
        "invalidated. The PyTorch Kandinsky runner does not support LoRA and will "
        "raise an explicit error.",
    ],
    icon="BsLayersHalf",
    inputs=[
        DiffusionModelInput("Model"),
        FileInput(
            "LoRA File",
            file_kind="pt",
            filetypes=[".safetensors", ".gguf"],
        ),
        SliderInput(
            "Strength",
            min=-2.0,
            max=2.0,
            default=1.0,
            precision=2,
            step=0.05,
        ),
        BoolInput("High Noise Stage (Wan)", default=False),
    ],
    outputs=[
        DiffusionModelOutput("Model"),
        DirectoryOutput("Directory"),
        TextOutput("Name"),
    ],
)
def apply_lora_node(
    model: DiffusionModelSpec,
    lora_file: Path,
    strength: float,
    high_noise: bool,
) -> tuple[DiffusionModelSpec, Path, str]:
    updated = add_lora(model, lora_file, strength, high_noise)
    return updated, updated.display_dir, updated.display_name
