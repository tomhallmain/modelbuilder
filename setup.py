"""
Setup script for Model Builder package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README if available
readme_file = Path(__file__).parent / "README.md"
long_description = ""
if readme_file.exists():
    with open(readme_file, "r", encoding="utf-8") as f:
        long_description = f.read()

# The version lives only in the repo-root VERSION file (app-release's --bump rewrites it).
version = (Path(__file__).parent / "VERSION").read_text(encoding="utf-8").strip()

setup(
    name="modelbuilder",
    version=version,
    description="A unified CLI application for building machine learning models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Model Builder Team",
    license="MIT",
    packages=find_packages(exclude=["tests", "tests.*"]),
    package_data={"mb": ["config/*.yaml"]},
    python_requires=">=3.8",
    install_requires=[
        "Pillow>=9.0.0",
        "numpy>=1.25.2,<3",
        "imageio>=2.31.0",
        "imageio-ffmpeg>=0.4.9",
        "pyyaml>=6.0",
        "cryptography>=41.0.0",
        "keyring>=24.0.0",
    ],
    extras_require={
        # Desktop UI (mb-gui, python -m ui).
        "gui": [
            "PySide6>=6.5.0",
        ],
        "pytorch": [
            "torch>=2.6.0",  # weights-only loading can be bypassed before 2.6 (CVE-2025-32434)
            "torchvision>=0.21.0",
            # Used by ``mb convert``/``mb export bundle``/``mb info`` SafeTensors support.
            "safetensors>=0.4.0",
        ],
        "keras": [
            "tensorflow>=2.10.0",
            # A crafted model file can run code on load before 3.16 (GHSA-h9wx-xjg7-vr2f).
            "keras>=3.16.0",
            # Keras 3.16.0 cannot save models with NumPy 1.x.
            "numpy>=2.0",
            # Exports Keras models to ONNX; 1.18 is the first release that handles Keras 3 models.
            "tf2onnx>=1.18.0",
            # Keras rotates and zooms the training images with it.
            "scipy>=1.10.0",
        ],
        "onnx": [
            "onnx>=1.12.0",
            # torch.onnx.export (PyTorch 2.x) imports onnxscript internally
            "onnxscript>=0.1.0",
            # int8/uint8 dynamic quantization (mb convert --quantize) and loading exported
            # graphs back to verify them
            "onnxruntime>=1.16.0",
        ],
        # Hugging Face vision backbones for mb train (e.g. siglip2_base_patch16_384).
        # PyTorch only; install "pytorch" alongside this. 4.50.0 is the first release
        # carrying SigLIP2.
        "transformers": [
            "transformers>=4.50.0",
        ],
        # Image-generation LoRA training (mb train --model-type image_generation_lora).
        # PyTorch only; install "pytorch" alongside this.
        "lora": [
            "diffusers>=0.30.0",  # Flux support
            "peft>=0.10.0",
            "transformers>=4.30.0",
            "safetensors>=0.4.0",
        ],
        # Text classification (mb train --model-type text_classification). scikit-learn
        # (with scipy) runs char_ngram_linear on CPU; the neural backends (embedding_probe,
        # encoder_finetune) also need "pytorch". 4.48.0 is the first transformers release
        # carrying ModernBERT, the encoder_finetune default.
        "text": [
            "scikit-learn>=1.3.0",
            "scipy>=1.10.0",
            "transformers>=4.48.0",
            "safetensors>=0.4.0",
        ],
        # MCP server (mb mcp). Not part of "all": the SDK needs Python 3.11.
        "mcp": [
            "mcp>=2.4,<3; python_version >= '3.11'",
            "psutil>=5.9; python_version >= '3.11'",
        ],
        "post-quantum": [
            "liboqs-python @ git+https://github.com/open-quantum-safe/liboqs-python.git",
        ],
        # Optional platform integrations for keyring / encryptor (not required for basic keyring).
        "keyring-extras": [
            "pyobjc-framework-Cocoa; sys_platform == 'darwin'",
            "dbus-python; sys_platform == 'linux'",
        ],
        "all": [
            "PySide6>=6.5.0",
            "torch>=2.6.0",  # weights-only loading can be bypassed before 2.6 (CVE-2025-32434)
            "torchvision>=0.21.0",
            "tensorflow>=2.10.0",
            # A crafted model file can run code on load before 3.16 (GHSA-h9wx-xjg7-vr2f).
            "keras>=3.16.0",
            # Keras 3.16.0 cannot save models with NumPy 1.x.
            "numpy>=2.0",
            # Exports Keras models to ONNX; 1.18 is the first release that handles Keras 3 models.
            "tf2onnx>=1.18.0",
            "onnx>=1.12.0",
            "onnxscript>=0.1.0",
            "onnxruntime>=1.16.0",
            "safetensors>=0.4.0",
            "diffusers>=0.30.0",  # Flux support
            "peft>=0.10.0",
            # 4.50.0 (SigLIP2) rather than the 4.30.0 the LoRA trainer alone needs.
            "transformers>=4.50.0",
            "scikit-learn>=1.3.0",
            "scipy>=1.10.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "mb=mb.cli:main",
        ],
        "gui_scripts": [
            "mb-gui=ui.app:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
