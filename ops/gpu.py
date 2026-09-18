"""Whether this machine has an accelerator — MASTER_PLAN §M10.

**Detected and reported, never assumed.** Three probes, each asking a different
piece of the vendor's own tooling, because any one of them can be absent on a
machine that does have a card: CuPy and Torch are optional installs, and
`nvidia-smi` is present without either. They are tried in that order and the
first that answers wins.

Separated from the rest of the hardware probe because it is the part that
reaches outside the process — an import that may not exist, a subprocess that
may not be on PATH — while core counts and memory are read from the OS. The
failure modes are different in kind, and so is what a caller does about them.

Nothing here raises. A machine with no accelerator is the ordinary case, not an
error, and an absent device reports as an empty tuple.
"""

from __future__ import annotations

from dataclasses import dataclass

from ops.probe import run_probe

__all__ = ["GpuDevice", "gpu_devices"]


@dataclass(frozen=True)
class GpuDevice:
    """One accelerator, as reported by its own tooling."""

    name: str
    memory_mb: int | None
    #: "cuda" or "unknown". The vendor's own word for what it is.
    backend: str


def _cupy_devices() -> tuple[GpuDevice, ...]:
    """Devices CuPy can open, or none."""
    try:
        import cupy  # type: ignore[import-not-found] # noqa: PLC0415 - optional

        found = []
        for index in range(cupy.cuda.runtime.getDeviceCount()):
            properties = cupy.cuda.runtime.getDeviceProperties(index)
            found.append(
                GpuDevice(
                    name=properties["name"].decode(errors="replace"),
                    memory_mb=int(properties["totalGlobalMem"] / 1e6),
                    backend="cuda",
                )
            )
    except Exception:  # noqa: BLE001 - absent, broken or driverless all mean "no"
        return ()
    return tuple(found)


def _torch_devices() -> tuple[GpuDevice, ...]:
    """Devices Torch can open, or none."""
    try:
        import torch  # type: ignore[import-not-found] # noqa: PLC0415 - optional

        if not torch.cuda.is_available():
            return ()
        found = [
            GpuDevice(
                name=torch.cuda.get_device_name(index),
                memory_mb=int(torch.cuda.get_device_properties(index).total_memory / 1e6),
                backend="cuda",
            )
            for index in range(torch.cuda.device_count())
        ]
    except Exception:  # noqa: BLE001 - as above
        return ()
    return tuple(found)


def _smi_devices() -> tuple[GpuDevice, ...]:
    """What the driver reports, for a machine with no Python GPU stack.

    Reported so the console can say "there is a card here, and nothing
    installed that could use it" — which is actionable, where silence is not.
    """
    output = run_probe(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    found = []
    for line in output.splitlines():
        name, _, memory = line.partition(",")
        digits = "".join(c for c in memory if c.isdigit())
        if name.strip():
            found.append(
                GpuDevice(
                    name=name.strip(),
                    memory_mb=int(digits) if digits else None,
                    backend="cuda",
                )
            )
    return tuple(found)


def gpu_devices() -> tuple[GpuDevice, ...]:
    """Accelerators this process could actually use.

    **Detected, never assumed, and never used without a verified path.** A GPU
    that exists is not a GPU that helps: the backtest loop is a sequential
    state machine over `Decimal` money and has nothing to offer one. What this
    answers is "could an accelerated path run here", so the console can say so
    and a future kernel has something to gate on.

    The libraries are asked first, because a device CuPy cannot open is not a
    device this process can use; the driver is asked last so a machine with a
    card and no Python GPU stack is still reported rather than looking bare.
    """
    return _cupy_devices() or _torch_devices() or _smi_devices()
