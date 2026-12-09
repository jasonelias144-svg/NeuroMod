"""Export the seven PyTorch coder tensors as a dynamic-batch ONNX graph."""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def graph_bytes(coder, seed):
    def value(name, kind, shape):
        return helper.make_tensor_value_info(name, kind, shape)

    arrays = [
        numpy_helper.from_array(t.detach().cpu().numpy(), name)
        for name, t in coder.named_parameters()
    ]
    arrays.append(
        numpy_helper.from_array(np.array([0, -1], dtype=np.int64), "flat_shape")
    )

    def op(kind, inputs, out, **attrs):
        return helper.make_node(kind, inputs, [out], name=out, **attrs)

    nodes = [
        op("Gather", ["embedding.weight", "ids"], "emb", axis=0),
        op("Reshape", ["emb", "flat_shape"], "flat"),
        op("Gemm", ["flat", "input.weight", "input.bias"], "linear1", transB=1),
        op("Tanh", ["linear1"], "hidden1"),
        op(
            "Gemm", ["hidden1", "residual.weight", "residual.bias"], "linear2", transB=1
        ),
        op("Tanh", ["linear2"], "residual"),
        op("Add", ["hidden1", "residual"], "hidden2"),
        op("Gemm", ["hidden2", "output.weight", "output.bias"], "logits", transB=1),
    ]
    graph = helper.make_graph(
        nodes,
        "NeuroMod2-v33-coder",
        [value("ids", TensorProto.INT64, ["batch", coder.context])],
        [value("logits", TensorProto.FLOAT, ["batch", coder.output.out_features])],
        arrays,
    )
    model = helper.make_model(
        graph,
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="NeuroMod2",
    )
    helper.set_model_props(model, {"release": "33.0.0", "resident": str(seed)})
    onnx.checker.check_model(model)
    return model.SerializeToString()
