"""Run LiteRT models one window at a time and time them on one CPU thread."""
import time
import numpy as np
from ai_edge_litert.interpreter import Interpreter


class LiteModel:
    def __init__(self, blob):
        self.it = Interpreter(model_content=blob, num_threads=1)
        self.it.allocate_tensors()
        self.i, self.o = self.it.get_input_details()[0], self.it.get_output_details()[0]

    def prepare(self, x):
        if self.i["dtype"] == np.int8:
            s, z = self.i["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127)
        return x.astype(self.i["dtype"])[None]

    def __call__(self, x):
        self.it.set_tensor(self.i["index"], self.prepare(x))
        self.it.invoke()
        y = self.it.get_tensor(self.o["index"])[0]
        if self.o["dtype"] == np.int8:
            s, z = self.o["quantization"]
            y = (y.astype("float32") - z) * s
        return y

    def predict(self, X):
        return np.stack([self(x) for x in X])

    def latency_us(self, x, warmup, runs):
        """Median invoke() time. Desktop CPU: NOT a microcontroller estimate."""
        self.it.set_tensor(self.i["index"], self.prepare(x))
        t = []
        for k in range(warmup + runs):
            a = time.perf_counter_ns(); self.it.invoke(); b = time.perf_counter_ns()
            if k >= warmup:
                t.append(b - a)
        return float(np.median(t)) / 1e3


def peak_activation_bytes(timesteps, channels, precision):
    """Largest input+output pair alive at once in a sequential run (analytic).

    A lower bound on tensor-arena RAM: runtime overhead and scratch are excluded.
    """
    T = timesteps
    sizes = [T * channels, T * 16, (T // 2) * 16, (T // 2) * 32, 32, 16]
    return max(a + b for a, b in zip(sizes, sizes[1:])) * (1 if precision == "INT8" else 4)
