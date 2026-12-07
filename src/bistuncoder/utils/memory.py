"""GPU memory snapshots used by diagnostics and later training runs."""

from __future__ import annotations


def vram_snapshot(device: int = 0) -> dict[str, int] | None:
    """Return current CUDA memory stats, or None when CUDA is unavailable."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
    }
