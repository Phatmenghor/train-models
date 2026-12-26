"""Run with /data/models mounted read-only and --network none in a CUDA worker."""
import gc
import json
import time
from pathlib import Path

import torch

from shadow import config
from shadow.components.translate import load_tokenizer


def probe_torch():
    assert torch.cuda.is_available()
    x = torch.ones((256, 256), device="cuda")
    assert (x @ x).sum().item() == 256**3
    allocated = torch.cuda.memory_allocated()
    del x
    torch.cuda.empty_cache()
    released = torch.cuda.memory_allocated()
    assert released < allocated
    # Limit only this process, without filling other processes' device memory.
    torch.cuda.set_per_process_memory_fraction(0.01)
    try:
        torch.empty(torch.cuda.get_device_properties(0).total_memory // 32,
                    device="cuda", dtype=torch.uint8)
    except torch.cuda.OutOfMemoryError:
        assert torch.ones(3, device="cpu").sum().item() == 3
    else:
        raise AssertionError("Allocator limit was not enforced")
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    assert torch.ones(3, device="cuda").sum().item() == 3
    print(json.dumps(dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                          allocated=allocated, after_release=released, allocator_recovery=True)))


def probe_translation():
    import ctranslate2
    folder, = (config.MODELS / "mt-nllb-600m").glob("*/model.bin")
    tokenizer = load_tokenizer(folder.parent)
    tokenizer.src_lang = "zho_Hans"
    tokens = [tokenizer.convert_ids_to_tokens(tokenizer.encode(text)) for text in ("你好。", "谢谢你。")]
    for device, precision in (("cuda", "int8_float16"), ("cpu", "int8")):
        start = time.perf_counter()
        model = ctranslate2.Translator(str(folder.parent), device=device, compute_type=precision, intra_threads=3)
        loaded = time.perf_counter()
        results = model.translate_batch(tokens, target_prefix=[["khm_Khmr"]] * len(tokens), beam_size=2)
        decoded = [tokenizer.decode(tokenizer.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True)
                   for r in results]
        end = time.perf_counter()
        assert all(any("\u1780" <= c <= "\u17ff" for c in s) for s in decoded), decoded
        model.unload_model()
        del model
        gc.collect()
        print(json.dumps(dict(ct2=ctranslate2.__version__, device=device, precision=precision,
                              load=loaded-start, inference=end-loaded, unload=time.perf_counter()-end,
                              translations=decoded), ensure_ascii=False))


def probe_onnx():
    import numpy as np
    import onnxruntime as ort
    print("ONNX Runtime", ort.__version__, ort.get_available_providers())
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return
    path, = (config.MODELS / "spk-diarization").glob("*/segmentation.onnx")
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = "/tmp/segmentation"
    sess = ort.InferenceSession(str(path), options, providers=["CUDAExecutionProvider"])
    audio = sess.get_inputs()[0]
    output = sess.run(None, {audio.name: np.zeros((1, 1, 160000), dtype=np.float32)})
    events = json.loads(Path(sess.end_profiling()).read_text())
    kernels = sum(e.get("args", {}).get("provider") == "CUDAExecutionProvider" for e in events)
    assert kernels and np.isfinite(output[0]).all()
    print("CUDA kernels", kernels, "segmentation output", output[0].shape)


if __name__ == "__main__":
    probe_torch()
    probe_translation()
    probe_onnx()
