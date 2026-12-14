"""Pytest configuration ensuring onnxruntime loads before sklearn on Windows."""

import onnxruntime  # noqa: F401
