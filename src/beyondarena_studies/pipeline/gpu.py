"""GPU settings for one job: hide the card, make training repeatable, keep a job inside a small machine.

The memory settings (``apply_gpu_limits``, ``release_cached_memory``) change how much memory a job holds
at once, not what it computes: predictions are the same up to floating-point rounding. The limits are
off unless the configuration asks for them. ``deterministic_kernels`` makes a trained model repeatable.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from beyondarena_studies.config import HardwareConfig


def hide_gpu() -> None:
    """Keep torch off the GPU in this process. Call before torch is imported.

    ``-1`` and not an empty string: Windows deletes an environment variable set to "".
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def allow_deterministic_cublas() -> None:
    """Let cuBLAS run deterministically. Call before the process makes its first GPU matrix product."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@contextmanager
def deterministic_kernels(enabled: bool) -> Iterator[None]:
    """Use deterministic CUDA kernels inside the block, then restore the previous settings.

    Some CUDA kernels used in training (embedding gradients, scatter additions) add in a different order
    on every run; on a small training set that is enough to train a different network. ``warn_only``
    keeps an operation that has no deterministic kernel running, with a warning.
    """
    if not enabled:
        yield
        return
    import torch

    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous[2], previous[3]


def release_cached_memory() -> None:
    """Give back the GPU memory and the pinned host memory that torch keeps cached after a cell.

    Torch keeps freed pinned (page-locked) host buffers for reuse. TabICLv2 offloads its column
    embeddings to such buffers, up to 32 GB; kept across cells, they leave the next cell little free
    RAM (33 GB of 47 on the L4 server during the first TabICLv2 cells).
    """
    import gc

    import torch

    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    empty_host_cache = getattr(torch._C, "_host_emptyCache", None)  # private API, present in torch 2.8
    if empty_host_cache is not None:
        empty_host_cache()


def apply_gpu_limits(hardware: HardwareConfig) -> None:
    """Apply the configured memory limits to this process."""
    import torch

    if hardware.gpu_memory_fraction is not None and torch.cuda.is_available():
        # A job that needs more fails with an out-of-memory error instead of spilling into shared
        # system memory, which on Windows freezes the machine.
        torch.cuda.set_per_process_memory_fraction(hardware.gpu_memory_fraction)
    if hardware.seldon_low_memory:
        limit_seldon_memory(query_chunk=hardware.seldon_query_chunk, cache_gb=hardware.seldon_cache_gb)
    if hardware.tabicl_cpu_offload_fraction is not None:
        limit_tabicl_host_memory(hardware.tabicl_cpu_offload_fraction)


def limit_tabicl_host_memory(fraction: float) -> None:
    """Let TabICL (tabicl 2.2.1) offload its column embeddings to at most ``fraction`` of the free RAM.

    TabICL keeps the column embeddings on the GPU when they fit; otherwise it moves them to CPU memory
    when they fit in ``cpu_safety_factor`` times the free RAM, and to memory-mapped files on disk past it.
    The TabArena wrapper sets that factor to 0.75; with the rest of the process on top, a 47 GB machine
    ran out of page cache and spent hours rereading files. Where the embeddings are stored does not change
    their values (the files keep the tensor's dtype).

    This patches a library internal of tabicl 2.2.1 and must be revisited for another version.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"tabicl_cpu_offload_fraction must be in (0, 1], got {fraction}")
    try:
        from tabicl._sklearn.base import TabICLBaseEstimator
    except ImportError:  # the Kumo environment has no tabicl
        return

    original_build = TabICLBaseEstimator._build_inference_config
    if getattr(original_build, "beyondarena_limited", False):
        original_build = original_build.__wrapped__

    def build_with_limit(self):
        original_build(self)
        self.inference_config_.COL_CONFIG.cpu_safety_factor = fraction

    build_with_limit.__wrapped__ = original_build
    build_with_limit.beyondarena_limited = True
    TabICLBaseEstimator._build_inference_config = build_with_limit


def limit_seldon_memory(*, query_chunk: int | None, cache_gb: float | None) -> None:
    """Make Seldon (neuralk-oss 0.3.0) fit in a small card.

    * One ensemble member at a time: the library sizes its member batches for large cards.
    * At most ``query_chunk`` test rows per forward pass. Query rows are computed independently, so the
      chunk size only lowers the peak (8,192 rows of 391 tokens overflowed an 8 GB card on sberbank).
    * At most ``cache_gb`` of encoded contexts kept on the GPU (8 GB by default); past it a member
      re-encodes its context at predict, with the same output.

    These patch library internals of neuralk-oss 0.3.0 and must be revisited for another version.
    """
    try:
        import neuralk_oss.inference._inference as inference
        import neuralk_oss.inference.estimator as estimator
    except ImportError:  # the Kumo environment has no neuralk-oss
        return

    inference.member_batch_size = lambda *args, **kwargs: 1

    original_init = estimator.SeldonICL.__init__

    def init_with_limits(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if query_chunk is not None:
            self.query_chunk_size = min(self.query_chunk_size, query_chunk)
        if cache_gb is not None and (self.max_cache_gb is None or self.max_cache_gb > cache_gb):
            self.max_cache_gb = cache_gb

    estimator.SeldonICL.__init__ = init_with_limits
