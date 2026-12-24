"""One way to open every ONNX model.

Each model has its own worker threads. By default they keep spinning for a moment after a run, and with several models
taking turns on one picture they steal time from the next one. Here they stop as soon as their run is done.

By default each model also keeps all the memory its largest run ever needed. Together that was 3 GB on a laptop with
16 GB, so here it is given back after each run. The outline decoder keeps its own: it is small, and faster that way.
"""
from __future__ import annotations

import os


def session(path, keep_memory: bool = False):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("ECHOES_TORCH_THREADS", max(1, (os.cpu_count() or 4) - 2)))
    so.add_session_config_entry("session.force_spinning_stop", "1")
    if not keep_memory:
        so.enable_cpu_mem_arena = so.enable_mem_pattern = False
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
