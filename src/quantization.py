"""Convert a trained Keras model to FP32, FP16 and full-integer INT8 LiteRT files."""
import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2


def convert(model, precision, calibration=None):
    fn = tf.function(lambda x: model(x, training=False)).get_concrete_function(
        tf.TensorSpec([1, *model.input_shape[1:]], tf.float32))
    # Freeze first: otherwise weights stay as runtime variables, not constants.
    fn = convert_variables_to_constants_v2(fn)
    c = tf.lite.TFLiteConverter.from_concrete_functions([fn])
    if precision == "FP16":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.target_spec.supported_types = [tf.float16]
    elif precision == "INT8":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = lambda: ([x[None]] for x in calibration)
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = c.inference_output_type = tf.int8
    return c.convert()


def calibration_set(X, y, n, seed):
    """Class-balanced sample of TRAINING windows."""
    rng = np.random.default_rng(seed)
    k = n // len(np.unique(y))
    pick = [rng.choice(np.flatnonzero(y == c), min(k, (y == c).sum()), replace=False)
            for c in np.unique(y)]
    return X[np.concatenate(pick)]


def weight_bytes(blob):
    """Bytes held by constant tensors, i.e. weights and biases without file overhead."""
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_content=blob, experimental_op_resolver_type=_ref())
    it.allocate_tensors()
    ops = it._get_ops_details()
    made = {i for op in ops for i in op["outputs"]}
    # Convolution, dense, and (FP16 only) the DEQUANTIZE that unpacks their weights;
    # shape and axis constants of other operators are not weights.
    kinds = ("CONV_2D", "FULLY_CONNECTED", "DEQUANTIZE")
    used = {i for op in ops if op["op_name"] in kinds for i in op["inputs"] if i >= 0}
    skip = made | {d["index"] for d in it.get_input_details()}
    size = sum(int(np.prod(d["shape"])) * np.dtype(d["dtype"]).itemsize
               for d in it.get_tensor_details() if d["index"] in used - skip)
    return size


def _ref():
    from ai_edge_litert.interpreter import OpResolverType
    return OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
