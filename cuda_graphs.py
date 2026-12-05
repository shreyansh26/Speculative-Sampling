import time
from collections.abc import Callable, Mapping

import torch


@torch.inference_mode()
def capture_cuda_graphs(
    stages: Mapping[str, Callable[[], None]],
    restore: Callable[[], None],
    device: torch.device | str | int,
) -> tuple[dict[str, torch.cuda.CUDAGraph], float]:
    """Return one graph per stage and the total setup time in seconds.

    Setup restores the CUDA RNG state so warmup does not consume request randomness.

    Args:
        stages: CUDA work to warm up in execution order, then capture separately.
        restore: Reset request state after each warmup round and after capture.
        device: CUDA device that owns the stage buffers and RNG state.
    """
    # Drain queued GPU work before starting the setup timer.
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    rng_state = torch.cuda.get_rng_state(device)
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        # Order side-stream warmup after work already queued on the caller's stream.
        # This wait returns immediately and is redundant here because the device
        # was synchronized above and the intervening setup queues no GPU work.
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            # Run three warmup passes before capture, resetting decoder state after each.
            for _ in range(3):
                for stage in stages.values():
                    stage()
                restore()
        # Order subsequent work on the caller's stream after side-stream warmup.
        torch.cuda.current_stream(device).wait_stream(stream)
        # Each graph retains its own memory pool for independent stage replay.
        graphs = {}
        for name, stage in stages.items():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                stage()
            graphs[name] = graph
        restore()
        # IMPORTANT: Eager warmup advances the live CUDA RNG. Capture leaves the
        # live RNG state intact and records how far each replay will advance it.
        # Restore the pre-warmup RNG state before decoding.
        torch.cuda.set_rng_state(rng_state, device)
        torch.cuda.synchronize(device)
    return graphs, time.perf_counter() - start
