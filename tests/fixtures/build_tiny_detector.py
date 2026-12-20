"""Builds tiny_detector.onnx, a stand-in detector small enough to commit. Needs the `onnx` package.

It has the real model's input and output layout and proposes two overlapping boxes whose score is the
mean brightness of the input. A white image therefore yields one detection after suppression and a
black image yields none, so a test can tell that pixels, runtime and post-processing are connected.
It is not a trained model and says nothing about accuracy.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SIZE = 320
# Two proposals as [cx, cy, w, h, score] rows in letterboxed pixels.
boxes = np.zeros((1, 5, 2), np.float32)
boxes[0, :4, 0] = [112, 136, 160, 80]
boxes[0, :4, 1] = [114, 137, 160, 80]
is_score = np.zeros((1, 5, 2), np.float32)
is_score[0, 4, :] = 1

graph = helper.make_graph(
    [
        helper.make_node("ReduceMean", ["images"], ["brightness"], keepdims=0),
        helper.make_node("Mul", ["is_score", "brightness"], ["scores"]),
        helper.make_node("Add", ["boxes", "scores"], ["output0"]),
    ],
    "tiny_detector",
    [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
    [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 2])],
    [numpy_helper.from_array(boxes, "boxes"), numpy_helper.from_array(is_score, "is_score")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name("tiny_detector.onnx"))
