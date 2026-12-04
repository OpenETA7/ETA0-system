"""RGB-D camera client for the existing OpenETA camera service.

The service owns the Orbbec USB device and publishes timestamp-paired frames.
Reading its API avoids opening a second native USB capture client from the
robot runtime, which can return stale depth packets while the service is active.
"""
from __future__ import annotations

import json
import struct
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from adapter.protocol import CameraFrame
from real.cameras.base import Camera, CameraConfig


def _api_url(device: str, path: str) -> str:
    parsed = urlsplit(device)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("service_rgbd requires an HTTP camera device URL")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def unpack_rgbd_response(payload: bytes) -> tuple[dict, dict, bytes]:
    """Decode the service's atomic ORGBD1 packet (metadata, depth, JPEG)."""
    magic = b"ORGBD1\0"
    if not payload.startswith(magic) or len(payload) < len(magic) + 4:
        raise ValueError("camera service returned an invalid RGB-D packet header")
    header_size = struct.unpack_from("<I", payload, len(magic))[0]
    start = len(magic) + 4
    end = start + header_size
    if header_size <= 0 or end > len(payload):
        raise ValueError("camera service returned a truncated RGB-D metadata header")
    try:
        state = json.loads(payload[start:end])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("camera service returned invalid RGB-D metadata") from exc
    shape = state.get("depth_shape")
    jpeg_size = state.get("jpeg_bytes")
    scale = state.get("depth_scale_mm")
    if (not isinstance(shape, list) or len(shape) != 2 or
            any(not isinstance(n, int) or n <= 0 for n in shape) or
            not isinstance(jpeg_size, int) or jpeg_size <= 0 or
            state.get("depth_dtype") != "u16le" or
            not isinstance(scale, (int, float)) or scale <= 0):
        raise ValueError("camera service RGB-D metadata is incomplete")
    jpeg_end = end + jpeg_size
    expected_end = jpeg_end + shape[0] * shape[1] * 2
    if expected_end != len(payload):
        raise ValueError("camera service returned a truncated or oversized RGB-D packet")
    jpeg = payload[end:jpeg_end]
    depth_raw = np.frombuffer(payload, dtype="<u2", count=shape[0] * shape[1],
                              offset=jpeg_end).reshape(shape)
    depth = depth_raw.astype(np.float32) * float(scale)
    return state, {"frame_id": state.get("frame_id"), "depth_mm": depth}, jpeg


def decode_service_frame(config: CameraConfig, state: dict, depth_payload: dict,
                         jpeg: bytes, *, now: float | None = None) -> CameraFrame:
    """Validate and decode one frame_id-consistent service RGB-D packet."""
    now = time.time() if now is None else float(now)
    expected_serial = (config.depth_probe.get("serial")
                       or config.intrinsics.get("camera_serial"))
    serial = state.get("serial")
    frame_id = state.get("frame_id")
    if not frame_id or not serial or (expected_serial and serial != expected_serial):
        raise ValueError(f"camera identity mismatch: expected={expected_serial} got={serial}")
    if depth_payload.get("frame_id") not in (None, frame_id):
        raise ValueError("RGB and depth responses refer to different frames")
    stamp = float(state.get("time", 0))
    if not 0 <= now - stamp <= 0.7:
        raise ValueError(f"camera service returned stale frame ({now-stamp:.3f}s)")
    skew_ms = float(state.get("rgb_depth_skew_ms", float("inf")))
    if not np.isfinite(skew_ms) or skew_ms > 40:
        raise ValueError(f"RGB/depth pair skew too large: {skew_ms:.3f}ms")

    depth_mm = np.asarray(depth_payload.get("depth_mm"), dtype=np.float32)
    rgb_bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise ValueError("camera service returned an invalid JPEG")
    rgb = rgb_bgr[:, :, ::-1]
    if depth_mm.ndim != 2 or depth_mm.shape != rgb.shape[:2]:
        raise ValueError(f"RGB/depth shape mismatch: {rgb.shape[:2]} vs {depth_mm.shape}")

    # /frame.jpg and /api/depth use the service's displayed orientation.
    # Restore the native packet orientation used by ProbeRGBDCamera, then apply
    # the robot-specific native depth rotation from its existing calibration.
    service_rotation = int(state.get("frame_rotation_deg", 0))
    depth_rotation = int(config.depth_probe.get("rotation_deg", 0))
    if service_rotation not in (0, 90, 180, 270) or depth_rotation not in (0, 90, 180, 270):
        raise ValueError("camera rotation must be one of 0, 90, 180, 270")
    if service_rotation:
        rgb = np.rot90(rgb, service_rotation // 90)
        depth_mm = np.rot90(depth_mm, service_rotation // 90)
    if depth_rotation:
        rgb = np.rot90(rgb, -depth_rotation // 90)
        depth_mm = np.rot90(depth_mm, -depth_rotation // 90)

    depth_m = np.ascontiguousarray(depth_mm / 1000.0, dtype=np.float32)
    valid = int(np.count_nonzero(np.isfinite(depth_m) & (depth_m > 0)))
    if valid < 100 and config.role != "wrist_primary":
        raise ValueError(f"scene camera has insufficient valid depth pixels: {valid}")
    intrinsics = dict(config.intrinsics)
    # The decoder first restores the service's display orientation and then
    # applies the camera-specific rotation shared by RGB and depth.  Expose
    # the resulting pixel orientation to downstream hand-eye validation.
    intrinsics.update(image_rotation_deg=depth_rotation,
                      camera_serial=serial, valid_depth_pixels=valid,
                      depth_measurement_available=valid >= 100,
                      depth_source="openeta_camera_service_api",
                      rgb_depth_pairing="service_frame_id", service_frame_id=frame_id,
                      rgb_depth_skew_ms=skew_ms)
    return CameraFrame(frame_id=config.name, rgb=np.ascontiguousarray(rgb), depth=depth_m,
                       intrinsics=intrinsics, extrinsics=dict(config.extrinsics),
                       timestamp_s=stamp, role=config.role)


class ServiceRGBDCamera(Camera):
    """Fetch a fresh, paired frame from the camera service HTTP API."""

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(config)
        self.timeout = float(config.depth_probe.get("request_timeout_s", 20))
        if self.timeout <= 0:
            raise ValueError("request_timeout_s must be positive")

    def start(self) -> None:
        _api_url(str(self.config.device), "/api/state")
        self._started = True

    @staticmethod
    def _json(url: str, timeout: float) -> dict:
        request = Request(url, headers={"Cache-Control": "no-cache"})
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            raise RuntimeError(f"camera API {url} returned HTTP {exc.code}: {detail}") from exc

    def read(self) -> CameraFrame:
        if not self._started:
            raise RuntimeError("ServiceRGBDCamera.read() called before start()")
        for attempt in range(3):
            try:
                return self._read_once()
            except (HTTPError, RuntimeError, ValueError) as exc:
                cause = exc if isinstance(exc, HTTPError) else exc.__cause__
                transient_http = isinstance(cause, HTTPError) and cause.code in (502, 503, 504)
                stale_frame = isinstance(exc, ValueError) and str(exc).startswith('camera service returned stale frame (')
                if not (transient_http or stale_frame) or attempt == 2:
                    raise
                # Restart the entire paired read. Never reuse a stale packet
                # or combine a previous depth frame with a new RGB image.
                time.sleep(.25)

    def _read_once(self) -> CameraFrame:
        base = str(self.config.device)
        request = Request(_api_url(base, "/api/rgbd"),
                          headers={"Cache-Control": "no-cache"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                packet = response.read(32 * 1024 * 1024 + 1)
        except HTTPError as exc:
            if exc.code == 404:
                # Older camera services expose independently addressable
                # state/depth/JPEG endpoints, but retain frames by frame_id.
                # Fetch all three by that ID so this is still an atomic pair.
                return self._read_frame_id_endpoints(base)
            detail = exc.read().decode(errors="replace")[:500]
            raise RuntimeError(f"camera API {request.full_url} returned HTTP {exc.code}: {detail}") from exc
        if len(packet) > 32 * 1024 * 1024:
            raise ValueError("camera service RGB-D packet exceeds 32 MiB")
        state, depth, jpeg = unpack_rgbd_response(packet)
        return decode_service_frame(self.config, state, depth, jpeg)

    def _read_frame_id_endpoints(self, base: str) -> CameraFrame:
        state = self._json(_api_url(base, "/api/state"), self.timeout)
        frame_id = state.get("frame_id")
        if not frame_id:
            raise ValueError("camera state endpoint omitted frame_id")
        query = urlencode({"frame_id": frame_id})

        def frame_url(path: str) -> str:
            parsed = urlsplit(_api_url(base, path))
            return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))

        depth = self._json(frame_url("/api/depth"), self.timeout)
        if depth.get("frame_id") != frame_id:
            raise ValueError("camera depth endpoint returned a different frame_id")
        image_request = Request(frame_url("/frame.jpg"),
                                headers={"Cache-Control": "no-cache"})
        with urlopen(image_request, timeout=self.timeout) as response:
            image_frame_id = response.headers.get("X-Frame-ID")
            if image_frame_id and image_frame_id != frame_id:
                raise ValueError("camera image endpoint returned a different frame_id")
            jpeg = response.read(16 * 1024 * 1024 + 1)
        if len(jpeg) > 16 * 1024 * 1024:
            raise ValueError("camera service JPEG exceeds 16 MiB")
        return decode_service_frame(
            self.config, state,
            {"frame_id": depth["frame_id"], "depth_mm": depth.get("depth_mm")},
            jpeg)

    def stop(self) -> None:
        self._started = False
