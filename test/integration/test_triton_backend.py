"""Test that the Triton backend plugin is properly structured."""
import pytest
import sys
import os

# Ensure the package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))


class TestBackendStructure:
    def test_compiler_import(self):
        from triton_metal.triton_backend.compiler import MetalBackend, MetalOptions
        assert MetalBackend is not None

    def test_driver_import(self):
        from triton_metal.triton_backend.driver import MetalDriver
        assert MetalDriver is not None

    def test_supports_target(self):
        from triton_metal.triton_backend.compiler import MetalBackend, MetalOptions
        from triton_metal.compiler import GPUTarget
        target = GPUTarget(backend="metal", arch="apple-m2", warp_size=32)
        assert MetalBackend.supports_target(target)
        target_cuda = GPUTarget(backend="cuda", arch=90, warp_size=32)
        assert not MetalBackend.supports_target(target_cuda)

    def test_driver_is_active(self):
        from triton_metal.triton_backend.driver import MetalDriver
        # Should be True on Apple Silicon Mac
        assert MetalDriver.is_active()

    def test_parse_options(self):
        from triton_metal.triton_backend.compiler import MetalBackend, MetalOptions
        from triton_metal.compiler import GPUTarget
        target = GPUTarget(backend="metal", arch="apple-m2", warp_size=32)
        backend = MetalBackend(target)
        opts = backend.parse_options({"num_warps": 8, "debug": True})
        assert opts.num_warps == 8
        assert opts.debug is True

    def test_add_stages(self):
        from triton_metal.triton_backend.compiler import MetalBackend
        from triton_metal.compiler import GPUTarget
        target = GPUTarget(backend="metal", arch="apple-m2", warp_size=32)
        backend = MetalBackend(target)
        opts = backend.parse_options({})
        stages = {}
        backend.add_stages(stages, opts)
        assert "ttir" in stages
        assert "ttgir" in stages
        assert "msl" in stages
        assert "metallib" in stages

    def test_hash_deterministic(self):
        from triton_metal.triton_backend.compiler import MetalBackend
        from triton_metal.compiler import GPUTarget
        target = GPUTarget(backend="metal", arch="apple-m2", warp_size=32)
        b1 = MetalBackend(target)
        b2 = MetalBackend(target)
        assert b1.hash() == b2.hash()

    def test_driver_get_target(self):
        from triton_metal.triton_backend.driver import MetalDriver
        driver = MetalDriver()
        target = driver.get_current_target()
        assert target.backend == "metal"
        assert target.warp_size == 32
        assert "apple" in str(target.arch)

    def test_driver_torch_device(self):
        from triton_metal.triton_backend.driver import MetalDriver
        import torch
        driver = MetalDriver()
        device = driver.get_active_torch_device()
        assert device.type in ("mps", "cpu")
