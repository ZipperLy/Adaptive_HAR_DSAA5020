"""Bind existing stages without copying parameters or training new networks."""

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class SharedComponentsAdapter:
    """All callables must use the SAME loaded model's layers/weights.

    PyTorch binding: provide model.eval() closures, torch.inference_mode,
    and tensor.detach().cpu().numpy. GPU bindings must supply synchronize.
    Stage 3 includes the final classification head.
    """

    input_shape: tuple[int, int]
    num_classes: int
    stage1: Callable
    head1: Callable
    stage2: Callable
    head2: Callable
    stage3: Callable
    to_numpy: Callable = np.asarray
    synchronize: Callable = lambda: None
    inference_context: Callable = nullcontext
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.input_shape) != 2 or any(d <= 0 for d in self.input_shape):
            raise ValueError("input_shape must contain positive time and channel dimensions")
        if self.num_classes < 2:
            raise ValueError("num_classes must be >= 2")


def bind_keras_liteattcnn(
    model: Any, *, model_factory: Callable, to_numpy: Callable,
    inference_context: Callable = nullcontext, synchronize: Callable = lambda: None,
) -> SharedComponentsAdapter:
    """Build five shared graph VIEWS of an already loaded Keras model.

    Pass keras.Model and keras.ops.convert_to_numpy for Keras 3 (any backend).
    Pass matching tf.keras.Model/converter for legacy TensorFlow. No backend
    import, deserialization, parameter initialization or training occurs here.
    A changed architecture/Group Dropout crossing a boundary needs a custom
    SharedComponentsAdapter and checkpoint-specific parity validation.
    """
    if list(model.output_names) != ["exit1", "exit2", "exit3"]:
        raise ValueError("Expected ordered softmax outputs exit1/exit2/exit3")
    shape = tuple(model.input_shape)
    if len(shape) != 3 or shape[0] not in (None, 1) or any(d is None for d in shape[1:]):
        raise ValueError("Expected fixed time/channels and batch None or 1")
    classes = [tuple(s)[-1] for s in model.output_shape]
    if len(set(classes)) != 1 or classes[0] is None:
        raise ValueError("Exit class dimensions must agree")
    f1 = model.get_layer("block1_pool").output
    f2 = model.get_layer("block2_pool").output
    root_inputs = model.inputs
    # Engine passes one tensor, not a singleton list. Match the Keras graph
    # structure to avoid warnings (or strict-structure errors) in Keras 3.
    if isinstance(root_inputs, (list, tuple)) and len(root_inputs) == 1:
        root_inputs = root_inputs[0]
    views = {}
    for name, inputs, outputs in [
        ("stage1", root_inputs, f1),
        ("head1", f1, model.outputs[0]),
        ("stage2", f1, f2),
        ("head2", f2, model.outputs[1]),
        ("stage3", f2, model.outputs[2]),
    ]:
        try:
            view = model_factory(inputs=inputs, outputs=outputs, name=f"part3_{name}")
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Cannot split {name}; provide a checkpoint-specific adapter") from exc
        views[name] = lambda x, view=view: view(x, training=False)
    return SharedComponentsAdapter(
        input_shape=shape[1:], num_classes=int(classes[0]), **views,
        to_numpy=to_numpy, inference_context=inference_context, synchronize=synchronize,
        metadata={"binding": "shared_keras_graph_views", "runtime_parity_required": True},
    )
