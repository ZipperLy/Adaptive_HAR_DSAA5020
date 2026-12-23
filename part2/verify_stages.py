"""Run from the extracted handoff root. No training or dataset is required."""
import json
import os
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"
import keras
import torch


def stages(model):
    pool1 = model.get_layer("block1_pool").output
    pool2 = model.get_layer("block2_pool").output
    y1, y2, y3 = [model.get_layer(f"exit{i}").output for i in (1, 2, 3)]
    return (keras.Model(model.input, [pool1, y1]),
            keras.Model(pool1, [pool2, y2]),
            keras.Model(pool2, y3))


if __name__ == "__main__":
    manifest = json.loads(Path("outputs_v2/part3_handoff_manifest.json").read_text())
    files = [path for s in manifest["splits"].values()
             for key in ("baseline_checkpoints", "group_dropout_checkpoints")
             for path in s[key]] + manifest["compound_robust_ablation"]["checkpoints"]
    assert len(set(files)) == len(files) == 21
    torch.set_num_threads(2)
    torch.manual_seed(42)
    x = torch.randn(3, 128, 18)
    x[1, :, 0:6] = 0
    x[2, :, 12:18] = x[2, :1, 12:18].clone()
    for path in files:
        keras.utils.clear_session()
        model = keras.saving.load_model(path, compile=False, safe_mode=True)
        assert model.count_params() == 93836
        first, second, third = stages(model)
        with torch.no_grad():
            direct = model(x, training=False)
            a, y1 = first(x, training=False)
            b, y2 = second(a, training=False)
            y3 = third(b, training=False)
            assert a.shape == (3, 64, 40) and b.shape == (3, 32, 80)
            for y, ref in zip([y1, y2, y3], direct, strict=True):
                assert y.shape == (3, 12)
                torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(y.sum(1), torch.ones_like(y[:, 0]))
        print("OK", path)
