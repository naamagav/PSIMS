"""Validated topology descriptions for analytic SIREN derivatives."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class _LayerSpec:
    linear: nn.Linear
    omega: float | None


@dataclass(frozen=True)
class _SirenSpec:
    layers: tuple[_LayerSpec, ...]
    output_scale: float
    source: str


class UnsupportedSirenTopology(RuntimeError):
    """Raised when a model cannot be mapped to the exact analytic SIREN spec."""


def _is_linear(module: nn.Module) -> bool:
    return isinstance(module, nn.Linear)


def _is_tiny_siren_layer(module: nn.Module) -> bool:
    return (
        hasattr(module, "linear")
        and isinstance(getattr(module, "linear"), nn.Linear)
        and hasattr(module, "omega")
    )


def _extract_tiny_siren(model: nn.Module) -> _SirenSpec | None:
    if model.__class__.__name__ != "TinySirenDisplacement":
        return None
    net = getattr(model, "net", None)
    if not isinstance(net, nn.Sequential):
        raise UnsupportedSirenTopology("TinySirenDisplacement.net is not nn.Sequential")

    modules = list(net)
    if len(modules) < 2:
        raise UnsupportedSirenTopology("TinySirenDisplacement.net is too short")
    if not _is_linear(modules[-1]):
        raise UnsupportedSirenTopology("TinySirenDisplacement final module is not nn.Linear")

    layers: list[_LayerSpec] = []
    for idx, module in enumerate(modules[:-1]):
        if not _is_tiny_siren_layer(module):
            raise UnsupportedSirenTopology(
                f"TinySirenDisplacement layer {idx} is not an exact SirenLayer-like module"
            )
        omega = float(getattr(module, "omega"))
        layers.append(_LayerSpec(linear=getattr(module, "linear"), omega=omega))
    layers.append(_LayerSpec(linear=modules[-1], omega=None))

    if layers[0].linear.in_features != 3 or layers[-1].linear.out_features != 3:
        raise UnsupportedSirenTopology(
            "TinySirenDisplacement must map 3D coordinates to 3D displacements"
        )
    return _SirenSpec(tuple(layers), output_scale=0.05, source="TinySirenDisplacement")


def _extract_idir_siren(model: nn.Module) -> _SirenSpec | None:
    if (
        model.__class__.__name__ != "Siren"
        or model.__class__.__module__ != "IDIR.networks.networks"
    ):
        return None
    layers_obj = getattr(model, "layers", None)
    if not isinstance(layers_obj, nn.Sequential):
        raise UnsupportedSirenTopology("IDIR Siren.layers is not nn.Sequential")
    modules = list(layers_obj)
    if len(modules) < 2:
        raise UnsupportedSirenTopology("IDIR Siren.layers is too short")
    if not all(isinstance(module, nn.Linear) for module in modules):
        bad = [type(module).__name__ for module in modules]
        raise UnsupportedSirenTopology(
            f"IDIR Siren.layers must contain only nn.Linear modules; got {bad}"
        )
    omega = getattr(model, "omega", None)
    if omega is None:
        raise UnsupportedSirenTopology("IDIR Siren has no omega attribute")
    if int(getattr(model, "n_layers", len(modules))) != len(modules):
        raise UnsupportedSirenTopology(
            f"IDIR Siren n_layers={getattr(model, 'n_layers', None)} does not match len(layers)={len(modules)}"
        )

    layers: list[_LayerSpec] = [
        _LayerSpec(linear=module, omega=float(omega)) for module in modules[:-1]
    ]
    layers.append(_LayerSpec(linear=modules[-1], omega=None))
    if layers[0].linear.in_features != 3 or layers[-1].linear.out_features != 3:
        raise UnsupportedSirenTopology(
            "IDIR Siren analytic bending only supports 3D input and 3D output"
        )
    return _SirenSpec(tuple(layers), output_scale=1.0, source="IDIR.networks.networks.Siren")


def extract_siren_spec(model: nn.Module) -> _SirenSpec:
    """Return an exact analytic spec for a supported SIREN-like module."""

    spec = _extract_tiny_siren(model)
    if spec is not None:
        return spec
    spec = _extract_idir_siren(model)
    if spec is not None:
        return spec
    raise UnsupportedSirenTopology(
        f"unsupported SIREN topology: {model.__class__.__module__}.{model.__class__.__name__}"
    )
