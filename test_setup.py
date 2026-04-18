"""Test if everything is OK"""


def test_imports():
    print("Testing imports...")

    try:
        import torch
        print(f"✓ PyTorch installed: {torch.__version__}")

        import transformers
        print(f"✓ Transformers installed: {transformers.__version__}")

        import fastapi
        print(f"✓ FastAPI installed: {fastapi.__version__}")

        import sklearn
        print(f"✓ Scikit-learn installed: {sklearn.__version__}")

        import yaml
        print(f"✓ PyYAML installed")

        print("\n All packages installed successfully!")

    except ImportError as e:
        print(f" Import error: {e}")


def test_gpu():
    import torch
    if torch.cuda.is_available():
        print(f"\n GPU Available: {torch.cuda.get_device_name(0)}")
    else:
        print("\n Running on CPU (this is fine for MiniLM!)")


if __name__ == "__main__":
    test_imports()
    test_gpu()