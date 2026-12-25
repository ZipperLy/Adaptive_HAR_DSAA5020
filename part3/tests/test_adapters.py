from types import SimpleNamespace

import numpy as np
import pytest

from adaptivehar_part3.adapters import bind_keras_liteattcnn
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.mock import MockStagedModel
from adaptivehar_part3.policies import Policy, PolicyConfig


def test_graph_binding_uses_original_boundaries_and_training_false():
    """Contract test with a graph-view factory, NOT a real Keras runtime test."""
    model = MockStagedModel()
    p1, p2 = object(), object()
    outputs = [object(), object(), object()]
    original = SimpleNamespace(
        input_shape=(None, 16, 6), output_shape=[(None, 3)] * 3,
        output_names=["exit1", "exit2", "exit3"], inputs=object(), outputs=outputs,
        get_layer=lambda name: SimpleNamespace(output={"block1_pool": p1, "block2_pool": p2}[name]),
    )
    expected = {"stage1": (original.inputs, p1), "head1": (p1, outputs[0]),
                "stage2": (p1, p2), "head2": (p2, outputs[1]), "stage3": (p2, outputs[2])}
    built, training_flags = [], []
    def factory(*, inputs, outputs, name):
        component = name.removeprefix("part3_")
        assert (inputs, outputs) == expected[component]
        built.append(component)
        def call(x, *, training):
            training_flags.append(training)
            return getattr(model, component)(x)
        return call
    adapter = bind_keras_liteattcnn(original, model_factory=factory, to_numpy=np.asarray)
    r = InferenceEngine(adapter, PolicyConfig(Policy.FULL)).predict_one(np.zeros((16, 6)), sample_id="binding")
    assert built == ["stage1", "head1", "stage2", "head2", "stage3"]
    assert training_flags == [False, False, False]
    assert r.exit_id == 3
    assert model.calls["head1"] == model.calls["head2"] == 0


def test_changed_output_contract_rejected():
    with pytest.raises(ValueError, match="ordered"):
        bind_keras_liteattcnn(SimpleNamespace(output_names=["exit3"]),
                            model_factory=lambda **kwargs: None, to_numpy=np.asarray)
