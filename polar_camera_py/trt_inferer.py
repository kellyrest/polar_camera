import os

import numpy as np


class TensorRTUnavailable(RuntimeError):
    pass


try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on runtime
    trt = None
    cuda = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


class TensorRTInferer:
    def __init__(self, engine_path, log_level=None):
        if trt is None or cuda is None:
            raise TensorRTUnavailable(str(_IMPORT_ERROR))
        if not os.path.exists(engine_path):
            raise FileNotFoundError(engine_path)

        self.logger = trt.Logger(
            trt.Logger.WARNING if log_level is None else log_level
        )
        trt.init_libnvinfer_plugins(self.logger, "")

        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context.")

        self.stream = cuda.Stream()
        self.input_tensor_name = None
        self.output_tensor_name = None
        self.input_shape = None
        self.output_shape = None
        self.input_dtype = None
        self.output_dtype = None
        self.input_host = None
        self.output_host = None
        self.input_device = None
        self.output_device = None
        self.bindings = [0] * self.engine.num_io_tensors

        self._allocate_buffers()
        self.uses_fp16 = self.input_dtype == np.float16

    def _allocate_buffers(self):
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(self.engine.get_tensor_shape(name))

            if any(dim < 0 for dim in shape):
                profile_shape = self.engine.get_tensor_profile_shape(name, 0)
                shape = tuple(profile_shape[1])
                self.context.set_input_shape(name, shape)

            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings[index] = int(device_mem)

            if mode == trt.TensorIOMode.INPUT:
                self.input_tensor_name = name
                self.input_shape = shape
                self.input_dtype = dtype
                self.input_host = host_mem
                self.input_device = device_mem
            else:
                self.output_tensor_name = name
                self.output_shape = shape
                self.output_dtype = dtype
                self.output_host = host_mem
                self.output_device = device_mem

        if self.input_tensor_name is None or self.output_tensor_name is None:
            raise RuntimeError("TensorRT engine must have one input and one output.")

        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            self.context.set_tensor_address(name, self.bindings[index])

    def infer(self, input_tensor):
        if hasattr(input_tensor, "detach"):
            input_array = input_tensor.detach().cpu().numpy()
        else:
            input_array = np.asarray(input_tensor)

        input_array = np.ascontiguousarray(input_array.astype(self.input_dtype, copy=False))
        if tuple(input_array.shape) != tuple(self.input_shape):
            raise ValueError(
                f"Expected input shape {self.input_shape}, got {tuple(input_array.shape)}"
            )

        np.copyto(self.input_host, input_array.ravel())
        cuda.memcpy_htod_async(self.input_device, self.input_host, self.stream)

        ok = self.context.execute_async_v3(stream_handle=self.stream.handle)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed.")

        cuda.memcpy_dtoh_async(self.output_host, self.output_device, self.stream)
        self.stream.synchronize()

        output = np.array(self.output_host, copy=True).reshape(self.output_shape)
        if output.ndim == 4 and output.shape[0] == 1:
            output = output[0]
        if output.ndim == 3 and output.shape[0] in (1, 3):
            output = np.transpose(output, (1, 2, 0))
        return output.astype(np.float32, copy=False)

    def close(self):
        if self.input_device is not None:
            self.input_device.free()
            self.input_device = None
        if self.output_device is not None:
            self.output_device.free()
            self.output_device = None
