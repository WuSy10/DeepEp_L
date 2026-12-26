"""Public V2.6 EPBuffer entry point and machine-aware workspace sizing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from .._machine import MachineSelector
from .._native import require_native
from ..backends.mesh_clos import ep as _mesh_clos
from ..backends.mesh_clos.ep import EPHandle

if TYPE_CHECKING:
    import torch.distributed as dist


class EPBuffer(_mesh_clos.EPBuffer, metaclass=MachineSelector):
    """Select Mesh+Clos, Global Clos or Mesh+PCIe for the V2.6 interface."""

    @staticmethod
    def get_buffer_size_hint(
        group: dist.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        allow_hybrid_mode: bool = True,
        allow_multiple_reduction: bool = True,
        *,
        machine_type: str = "auto",
        rootinfo_path: Optional[str] = None,
    ) -> int:
        """Use the selected backend's layout without constructing a Buffer."""
        require_native("EPBuffer.get_buffer_size_hint")
        from .._machine import _TRANSPORT_BY_MACHINE, select

        machine = select(machine_type, rootinfo_path=rootinfo_path)["machine_type"]
        if machine in _TRANSPORT_BY_MACHINE:
            from ..backends.direct.api import EPBuffer as DirectEPBuffer

            return DirectEPBuffer.get_buffer_size_hint(
                group,
                num_max_tokens_per_rank,
                hidden,
                num_topk,
                use_fp8_dispatch,
                allow_hybrid_mode,
                allow_multiple_reduction,
                _TRANSPORT_BY_MACHINE[machine],
            )
        return _mesh_clos.EPBuffer.get_buffer_size_hint(
            group,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            use_fp8_dispatch,
            allow_hybrid_mode,
            allow_multiple_reduction,
        )


def _group_topology(group) -> tuple[str, int]:
    from .._machine import select

    if not callable(getattr(group, "size", None)):
        raise TypeError("group_or_buffer must be a process group or EPBuffer")
    return select()["machine_type"], group.size()


def get_physical_domain_size(group_or_buffer) -> tuple[int, int]:
    """Reuse the buffer's topology or check this rank's machine for a group query."""
    if isinstance(group_or_buffer, (EPBuffer, _mesh_clos.EPBuffer)):
        return group_or_buffer.get_physical_domain_size()
    machine, size = _group_topology(group_or_buffer)
    if machine == "mesh_clos":
        return _mesh_clos._physical_domain_size(size)
    from ..backends.direct.ep import _domain_size

    return _domain_size(size)


def get_logical_domain_size(group_or_buffer, allow_hybrid_mode: Optional[bool] = None) -> tuple[int, int]:
    if isinstance(group_or_buffer, (EPBuffer, _mesh_clos.EPBuffer)):
        return group_or_buffer.get_logical_domain_size(allow_hybrid_mode)
    machine, size = _group_topology(group_or_buffer)
    if machine == "mesh_clos":
        return _mesh_clos._logical_domain_size(size, allow_hybrid_mode)
    from ..backends.direct.ep import _domain_size

    return _domain_size(size, allow_hybrid_mode)


__all__ = ["EPBuffer", "EPHandle", "get_physical_domain_size", "get_logical_domain_size"]
