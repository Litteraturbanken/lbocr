"""Fenrir: Swe19centOCR-8B with our own adapter, for both fraktur and roman type.

Everything here except `client` runs in a separate Python environment, because mlx-vlm and Kraken
need different versions of safetensors. `client` starts `worker` there and sends it one page at a time.
"""
