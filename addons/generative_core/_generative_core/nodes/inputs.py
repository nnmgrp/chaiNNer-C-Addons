"""chaiNNer wire types for the plugin's model descriptor."""

from __future__ import annotations

from api import BaseInput, BaseOutput

from ..core.types import DiffusionModelSpec


class DiffusionModelInput(BaseInput[DiffusionModelSpec]):
    """Input for an immutable :class:`DiffusionModelSpec`."""

    def __init__(self, label: str = "Model") -> None:
        super().__init__(
            "DiffusionModel",
            label,
            kind="generic",
            has_handle=True,
            associated_type=DiffusionModelSpec,
        )
        # Navi only knows the types compiled into the frontend (PyTorchModel,
        # OnnxModel, ...). Declaring ours here registers it at schema load, so
        # the editor can parse "DiffusionModel" without rebuilding Electron.
        self.type_definitions = "struct DiffusionModel;"

    def enforce(self, value: object) -> DiffusionModelSpec:
        assert isinstance(value, DiffusionModelSpec), (
            f"The input {self.label} takes a DiffusionModelSpec, "
            f"not a {type(value).__name__}."
        )
        return value


class DiffusionModelOutput(BaseOutput[DiffusionModelSpec]):
    """Output carrying an immutable :class:`DiffusionModelSpec`."""

    def __init__(self, label: str = "Model") -> None:
        super().__init__(
            "DiffusionModel",
            label,
            kind="generic",
            has_handle=True,
            associated_type=DiffusionModelSpec,
        )


__all__ = ["DiffusionModelInput", "DiffusionModelOutput"]
