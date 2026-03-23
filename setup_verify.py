"""Verify that all dependencies and hardware are correctly configured."""

import sys


def check(name: str, fn):
    try:
        result = fn()
        print(f"  [OK] {name}: {result}")
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def main():
    ok = True
    print("=== Environment Verification ===\n")

    # Python version
    ok &= check("Python version", lambda: sys.version.split()[0])

    # PyTorch + CUDA
    print()
    import torch
    ok &= check("PyTorch version", lambda: torch.__version__)
    ok &= check("CUDA available", lambda: torch.cuda.is_available())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            ok &= check(f"GPU {i}", lambda i=i: f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory // 1024**2} MB)")

    # Key packages
    print()
    import diffusers
    ok &= check("diffusers", lambda: diffusers.__version__)
    import transformers
    ok &= check("transformers", lambda: transformers.__version__)
    import accelerate
    ok &= check("accelerate", lambda: accelerate.__version__)
    import google.genai
    ok &= check("google-genai", lambda: google.genai.__version__ if hasattr(google.genai, '__version__') else "installed")
    import pydantic
    ok &= check("pydantic", lambda: pydantic.__version__)

    # API keys
    print()
    from dotenv import load_dotenv
    import os
    load_dotenv()
    ok &= check("GEMINI_API_KEY", lambda: "set" if os.getenv("GEMINI_API_KEY") else "MISSING")
    ok &= check("HF_TOKEN", lambda: "set" if os.getenv("HF_TOKEN") else "MISSING")

    # Config
    print()
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    ok &= check("config.yaml", lambda: f"loaded ({cfg['video']['base_model']})")

    print()
    print("=== ALL CHECKS PASSED ===" if ok else "=== SOME CHECKS FAILED ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
