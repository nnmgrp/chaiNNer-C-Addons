"""Registration entry point for the shared generative backend package.

Inside chaiNNer the plugin must not register a *new* :class:`api.Package`: the
server builds ``node_loading.package_loaded`` from its fixed ``PACKAGES`` tuple,
so an extra package would raise ``KeyError`` when a node fails to load. Instead
we attach a ``sdcpp`` category to an already registered package (PyTorch first,
since that is where the loader bridge lives). Imported in isolation (unit
tests), the plugin registers a standalone package so ``api.registry`` works.

The category id is intentionally ``sdcpp`` (display name ``SD.cpp``) and the node
schema ids stay ``chainner:sdcpp:*`` so existing ``.chn`` graphs keep loading —
even though the canonical node implementations now live here and are shared with
the optional SD.cpp and DiffSynth engine addons.
"""

from __future__ import annotations

from api import Category, Package, add_package, registry

DESCRIPTION = (
    "Shared generative nodes (SD.cpp C API v2, DiffSynth-Studio and PyTorch "
    "Kandinsky ImageSR) with immutable LoRA chaining and GGUF architecture "
    "probing."
)


def _host_package() -> Package | None:
    """An already registered chaiNNer package to host our category."""

    packages = list(registry.packages.values())
    if not packages:
        return None
    for preferred in ("chaiNNer_pytorch", "chaiNNer_external"):
        for package in packages:
            if package.id == preferred:
                return package
    return packages[0]


def _register() -> tuple[Package, Category]:
    host = _host_package()
    if host is None:
        package = add_package(
            __file__,
            id="sdcpp",
            name="SD.cpp (C API v2) / PyTorch",
            description=DESCRIPTION,
            icon="BsMagic",
            color="#4b8bbe",
        )
        category = package.add_category(
            "sdcpp", DESCRIPTION, icon="BsMagic", color="#4b8bbe"
        )
        category.name = "SD.cpp"
        return package, category

    for category in host.categories:
        if category.id == "sdcpp":
            return host, category

    # The category id is "sdcpp" so server.package_of() can resolve the
    # "chainner:sdcpp:*" schema ids to this host package; the display name is
    # set afterwards because add_category() derives the id from the name.
    category = host.add_category("sdcpp", DESCRIPTION, icon="BsMagic", color="#4b8bbe")
    category.name = "SD.cpp"
    return host, category


package, category = _register()
nodes_group = category.add_node_group("SD.cpp / PyTorch")

# External packages are not enumerated by the server's package walker, so the
# node modules must register themselves when this package is imported directly.
from . import nodes  # noqa: E402,F401

__all__ = ["category", "nodes_group", "package"]
