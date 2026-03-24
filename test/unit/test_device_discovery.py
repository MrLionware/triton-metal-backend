"""
Test Metal device discovery and capability querying.
"""
import sys
import platform
import pytest

if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("Requires macOS on Apple Silicon", allow_module_level=True)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent / "python"))

from triton_metal.metal_utils import get_metal_device, get_device_capabilities


class TestDeviceDiscovery:

    def test_device_exists(self):
        device = get_metal_device()
        assert device is not None

    def test_device_name(self):
        device = get_metal_device()
        name = device.name()
        assert isinstance(name, str)
        assert len(name) > 0
        print(f"Device: {name}")

    def test_capabilities_complete(self):
        device = get_metal_device()
        caps = get_device_capabilities(device)

        required_keys = [
            "name", "gpu_family", "max_threadgroup_size",
            "max_threadgroup_memory", "max_buffer_length",
            "simd_width", "has_unified_memory",
        ]
        for key in required_keys:
            assert key in caps, f"Missing capability: {key}"

    def test_apple_silicon_properties(self):
        device = get_metal_device()
        caps = get_device_capabilities(device)

        # All Apple Silicon has these properties
        assert caps["simd_width"] == 32
        assert caps["has_unified_memory"] is True
        assert caps["max_threadgroup_memory"] >= 16384  # At least 16KB
        assert "apple" in caps["gpu_family"].lower()

    def test_gpu_family_detection(self):
        device = get_metal_device()
        caps = get_device_capabilities(device)
        family = caps["gpu_family"]

        # Should be one of the known families
        known_families = ["apple-m1", "apple-m2", "apple-m3", "apple-m4", "apple-unknown"]
        assert family in known_families, f"Unknown GPU family: {family}"
        print(f"GPU Family: {family}")

    def test_capabilities_print(self):
        """Print all capabilities for manual inspection."""
        device = get_metal_device()
        caps = get_device_capabilities(device)
        print("\n=== Metal Device Capabilities ===")
        for k, v in caps.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
