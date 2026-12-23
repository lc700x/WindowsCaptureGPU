import os
import ctypes
import torch
import threading
import time
from typing import Optional
from ._wc_cuda import WcCapture as _NativeWcCapture
from .cross import CrossBridge as _CrossBridge

__all__ = ["WindowsCapture", "Frame", "InternalCaptureControl", "get_luid", "list_windows"]


# --- Utilities ---
def list_windows():
    """Returns a list of (hwnd, title) for all visible windows."""
    EnumWindows = ctypes.windll.user32.EnumWindows
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    GetWindowText = ctypes.windll.user32.GetWindowTextW
    GetWindowTextLength = ctypes.windll.user32.GetWindowTextLengthW
    IsWindowVisible = ctypes.windll.user32.IsWindowVisible

    titles = []

    def foreach_window(hwnd, lParam):
        if IsWindowVisible(hwnd):
            length = GetWindowTextLength(hwnd)
            if length > 0:
                buff = ctypes.create_unicode_buffer(length + 1)
                GetWindowText(hwnd, buff, length + 1)
                titles.append((hwnd, buff.value))
        return True

    EnumWindows(EnumWindowsProc(foreach_window), 0)
    return titles


# --- CUDA Management (Internal) ---
_cudart = None


def _get_cudart():
    global _cudart
    if _cudart is None:
        torch_dir = os.path.dirname(torch.__file__)
        site_packages = os.path.dirname(torch_dir)

        candidates = [
            os.path.join(torch_dir, "lib"),
            os.path.join(site_packages, "nvidia", "cuda_runtime", "bin"),
        ]

        cudart_path = None
        for lib_dir in candidates:
            if not os.path.exists(lib_dir):
                continue
            for f in os.listdir(lib_dir):
                if f.startswith("cudart64") and f.endswith(".dll"):
                    cudart_path = os.path.join(lib_dir, f)
                    break
            if cudart_path:
                break

        if not cudart_path:
            raise RuntimeError("Could not find cudart64_*.dll in torch/lib or nvidia/cuda_runtime/bin")

        _cudart = ctypes.WinDLL(cudart_path)

        # API Definitions
        _cudart.cudaGraphicsD3D11RegisterResource.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        _cudart.cudaGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        _cudart.cudaGraphicsMapResources.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        _cudart.cudaGraphicsUnmapResources.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        _cudart.cudaGraphicsSubResourceGetMappedArray.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        _cudart.cudaMemcpy2DFromArray.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        _cudart.cudaMemcpy2DFromArrayAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _cudart.cudaSetDevice.argtypes = [ctypes.c_int]
    return _cudart


def get_luid(device_id=0):
    if ctypes.windll.nvcuda.cuInit(0) != 0:
        raise RuntimeError("Failed to initialize CUDA Driver API")
    device = ctypes.c_int()
    ctypes.windll.nvcuda.cuDeviceGet(ctypes.byref(device), device_id)
    luid_buf = ctypes.create_string_buffer(8)
    mask = ctypes.c_uint()
    ctypes.windll.nvcuda.cuDeviceGetLuid(luid_buf, ctypes.byref(mask), device)
    luid_bytes = luid_buf.raw
    low = int.from_bytes(luid_bytes[:4], "little")
    high = int.from_bytes(luid_bytes[4:], "little", signed=True)
    return low, high


# --- Interface Classes ---


class Frame:
    def __init__(self, tensor: torch.Tensor, width: int, height: int, configuration_iteration: int = 0):
        self.frame_buffer = tensor  # This is the PyTorch CUDA Tensor
        self.width = width
        self.height = height
        self.configuration_iteration = int(configuration_iteration)


class InternalCaptureControl:
    def __init__(self, capture_instance):
        self._capture = capture_instance

    def stop(self):
        self._capture.stop()


class _DX11ToPyTorchBridge:
    def __init__(self, texture_ptr, width, height, device_id=0, reuse_output_buffer=False, output_buffer_count=3):
        self.width = width
        self.height = height
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.reuse_output_buffer = bool(reuse_output_buffer)
        self.output_buffer_count = max(2, int(output_buffer_count))
        self._buffer_pool = []
        self._pool_index = 0
        self.resource = ctypes.c_void_p()
        self.cudart = _get_cudart()
        self.cudart.cudaSetDevice(device_id)
        res = self.cudart.cudaGraphicsD3D11RegisterResource(ctypes.byref(self.resource), texture_ptr, 0)
        if res != 0:
            raise RuntimeError(f"cudaGraphicsD3D11RegisterResource failed: {res}")

    def _acquire_target_tensor(self):
        if not self.reuse_output_buffer:
            return torch.empty((self.height, self.width, 4), dtype=torch.uint8, device=self.device)

        if not self._buffer_pool:
            self._buffer_pool = [
                torch.empty((self.height, self.width, 4), dtype=torch.uint8, device=self.device)
                for _ in range(self.output_buffer_count)
            ]

        tensor = self._buffer_pool[self._pool_index]
        self._pool_index = (self._pool_index + 1) % self.output_buffer_count
        return tensor

    def update(self, stream):
        """Copies from DX11 texture to a CUDA tensor on a dedicated stream."""
        target_tensor = self._acquire_target_tensor()

        h_stream = ctypes.c_void_p(stream.cuda_stream)
        res = self.cudart.cudaGraphicsMapResources(1, ctypes.byref(self.resource), h_stream)
        if res != 0:
            return None
        try:
            cu_array = ctypes.c_void_p()
            self.cudart.cudaGraphicsSubResourceGetMappedArray(ctypes.byref(cu_array), self.resource, 0, 0)
            # Use Async version to respect the dedicated stream
            self.cudart.cudaMemcpy2DFromArrayAsync(
                target_tensor.data_ptr(),
                self.width * 4,
                cu_array,
                0,
                0,
                self.width * 4,
                self.height,
                3,  # cudaMemcpyDeviceToDevice
                h_stream,
            )
        finally:
            self.cudart.cudaGraphicsUnmapResources(1, ctypes.byref(self.resource), h_stream)

        return target_tensor

    def __del__(self):
        if hasattr(self, "resource") and self.resource:
            try:
                self.cudart.cudaGraphicsUnregisterResource(self.resource)
            except Exception:
                pass


class WindowsCapture:
    def __init__(
        self,
        cursor_capture: Optional[bool] = True,
        draw_border: Optional[bool] = None,
        secondary_window: Optional[bool] = None,
        minimum_update_interval: Optional[int] = None,
        dirty_region: Optional[bool] = None,
        monitor_index: Optional[int] = None,
        window_name: Optional[str] = None,
        window_hwnd: Optional[int] = None,
        device_id: int = 0,  # Custom addition for CUDA
        reuse_output_buffer: bool = False,
        output_buffer_count: int = 3,
        excluded_window_handles: Optional[list[int]] = None,
    ):
        # Resolve LUID if possible, else fallback to default
        try:
            low, high = get_luid(device_id)
            luid = (low, high)
        except Exception:
            luid = None

        self.device_id = device_id
        self._minimum_update_interval_ms = max(0, int(minimum_update_interval or 0))
        self._native_window_exclusion_available = callable(getattr(_NativeWcCapture, 'set_excluded_windows', None))
        self._excluded_window_handles = tuple(sorted({int(hwnd) for hwnd in (excluded_window_handles or ())}))
        if any(hwnd <= 0 for hwnd in self._excluded_window_handles):
            raise ValueError('Window handles must be positive')
        self._window_exclusion_requested = excluded_window_handles is not None
        self._required_configuration_iteration = 0
        self._inner = _NativeWcCapture(
            luid=luid, monitor_index=monitor_index, window_hwnd=window_hwnd, window_title=window_name,
            cursor_capture=bool(cursor_capture),
            minimum_update_interval_ms=self._minimum_update_interval_ms,
            excluded_window_handles=(
                list(self._excluded_window_handles) if self._window_exclusion_requested and self._native_window_exclusion_available else None
            ),
        )
        self.frame_handler = None
        self.closed_handler = None
        self._bridge = None
        self._bridges = {}
        self._cross = None
        self._reuse_output_buffer = bool(reuse_output_buffer)
        self._output_buffer_count = max(2, int(output_buffer_count))
        self._running = False
        self._loop_thread = None
        self._control = InternalCaptureControl(self)
        self._last_id = 0
        self._stream = None
        self._minimum_update_interval_s = self._minimum_update_interval_ms / 1000.0

    @property
    def window_exclusion_available(self) -> bool:
        return self._native_window_exclusion_available

    @property
    def window_exclusion_configuration_iteration(self) -> int:
        native_iteration = int(getattr(self._inner, 'required_configuration_iteration', 0) or 0)
        if native_iteration > self._required_configuration_iteration:
            self._required_configuration_iteration = native_iteration
        return self._required_configuration_iteration

    def set_excluded_windows(self, window_handles) -> int:
        if not self._native_window_exclusion_available:
            raise RuntimeError('Native WGC window exclusion is unavailable')
        handles = tuple(sorted({int(hwnd) for hwnd in window_handles}))
        if any(hwnd <= 0 for hwnd in handles):
            raise ValueError('Window handles must be positive')
        iteration = int(self._inner.set_excluded_windows(list(handles)))
        self._excluded_window_handles = handles
        self._window_exclusion_requested = True
        self._required_configuration_iteration = iteration
        return iteration

    def _d2s_apply_global_window_exclusion(self):
        if not self._window_exclusion_requested:
            return
        failed = [hwnd for hwnd in self._excluded_window_handles
                  if not _d2s_set_window_capture_affinity(hwnd, 0x11)]
        print('[wc-cuda] Falling back to global capture exclusion; remote SBS will be hidden', flush=True)
        if failed:
            print(f'[wc-cuda] Could not exclude HWNDs {failed} from capture', flush=True)

    def event(self, handler):
        if handler.__name__ == "on_frame_arrived":
            self.frame_handler = handler
        elif handler.__name__ == "on_closed":
            self.closed_handler = handler
        return handler

    def start(self):
        """Starts the capture and blocks (emulating windows-capture behavior)."""
        if not self.frame_handler:
            raise Exception("on_frame_arrived handler not set")

        # Initialize a dedicated stream for this capture session
        self._stream = torch.cuda.Stream(device=self.device_id)

        if self._window_exclusion_requested and not self._native_window_exclusion_available:
            self._d2s_apply_global_window_exclusion()
        try:
            self._inner.start()
        except Exception:
            self._d2s_apply_global_window_exclusion()
            raise
        self._running = True
        self._last_id = 0

        # Wait for thread to initialize (up to 1 second)
        start_wait = time.time()
        while not self._inner.is_alive() and time.time() - start_wait < 1.0:
            err = self._inner.get_last_error()
            if err:
                self._d2s_apply_global_window_exclusion()
                raise RuntimeError(err)
            time.sleep(0.01)

        try:
            next_transfer_time = 0.0
            while self._running:
                # Pace before interop, then fetch the newest native frame.
                # Software pacing after the callback is too late to save GPU work.
                if self._minimum_update_interval_s > 0.0:
                    delay = next_transfer_time - time.perf_counter()
                    if delay > 0.0:
                        time.sleep(delay)
                    if not self._running:
                        break
                    next_transfer_time = time.perf_counter() + self._minimum_update_interval_s
                # Use a small timeout to keep Python responsive (Ctrl+C)
                res = self._inner.get_frame(self._last_id, timeout=0.1)
                if res:
                    gpu_frame, new_id = res
                    self._last_id = new_id

                    w, h = gpu_frame.width, gpu_frame.height
                    ow, oh = gpu_frame.original_width, gpu_frame.original_height
                    native_value = getattr(self._inner, 'required_configuration_iteration', 0)
                    native_iteration = int(native_value() if callable(native_value) else native_value) or 0
                    if native_iteration > self._required_configuration_iteration:
                        self._required_configuration_iteration = native_iteration
                    if int(getattr(gpu_frame, 'configuration_iteration', 0)) < self._required_configuration_iteration:
                        continue
                    native_iteration = int(getattr(self._inner, 'required_configuration_iteration', 0) or 0)
                    if native_iteration > self._required_configuration_iteration:
                        self._required_configuration_iteration = native_iteration
                    if int(getattr(gpu_frame, 'configuration_iteration', 0)) < self._required_configuration_iteration:
                        continue
                    if int(getattr(gpu_frame, 'configuration_iteration', 0)) < self._required_configuration_iteration:
                        continue
                    if getattr(gpu_frame, 'cross_slot', -1) >= 0:
                        # Captured on the monitor's card; see src/cross.rs.
                        if self._cross is None:
                            self._cross = _CrossBridge(
                                self._inner, _get_cudart(), self.device_id,
                                reuse_output_buffer=self._reuse_output_buffer,
                                output_buffer_count=self._output_buffer_count,
                            )
                        bridge = self._cross.select(gpu_frame)
                        if bridge is None:
                            continue
                    else:
                        texture_ptr = int(gpu_frame.texture_ptr)
                        bridge_key = (w, h, texture_ptr)
                        bridge = self._bridges.get(bridge_key)
                        if bridge is None:
                            bridge = _DX11ToPyTorchBridge(
                                gpu_frame.texture_ptr,
                                w,
                                h,
                                self.device_id,
                                reuse_output_buffer=self._reuse_output_buffer,
                                output_buffer_count=self._output_buffer_count,
                            )
                            self._bridges[bridge_key] = bridge
                    self._bridge = bridge

                    # Queue the copy on the dedicated stream.
                    current_stream = torch.cuda.current_stream(device=self.device_id)
                    if self._reuse_output_buffer:
                        # Don't overwrite a pooled buffer until any consumer GPU
                        # work queued on the current stream has finished.
                        self._stream.wait_stream(current_stream)
                    tensor = bridge.update(self._stream)
                    if tensor is not None:
                        # Make the current stream wait without blocking the CPU,
                        # so consumer ops (including .cpu()) see a completed copy.
                        current_stream.wait_stream(self._stream)
                        # Slice the tensor to original size to remove alignment padding
                        sliced_tensor = tensor[:oh, :ow]
                        frame = Frame(
                            sliced_tensor, ow, oh,
                            int(getattr(gpu_frame, 'configuration_iteration', 0)),
                        )
                        self.frame_handler(frame, self._control)
                else:
                    # If no frame arrived, check if the capture thread is still alive
                    if not self._inner.is_alive():
                        err = self._inner.get_last_error()
                        if err:
                            self._d2s_apply_global_window_exclusion()
                            raise RuntimeError(err)
                        break
        finally:
            if self._cross is not None:
                self._cross.close()
                self._cross = None
            self.stop()
            if self.closed_handler:
                self.closed_handler()

    def start_free_threaded(self):
        """Starts the capture on a background thread."""
        self._loop_thread = threading.Thread(target=self.start, daemon=True)
        self._loop_thread.start()
        return self

    def stop(self):
        self._running = False
        self._inner.stop()

    def wait(self):
        """Waits for the background thread to finish."""
        if self._loop_thread:
            self._loop_thread.join()

# D2S: global capture fallback.
def _d2s_set_window_capture_affinity(hwnd, affinity):
    try:
        setter = ctypes.windll.user32.SetWindowDisplayAffinity
        setter.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        setter.restype = ctypes.c_int
        return bool(setter(ctypes.c_void_p(int(hwnd)), int(affinity)))
    except Exception:
        return False
