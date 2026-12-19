# =====================================================================
# CRITICAL DEPLOYMENT ARCHITECTURE REQUIREMENT
# =====================================================================
# The procedural environment bootstrap logic below MUST execute in the
# global scope before any local package imports are evaluated.
# =====================================================================

import importlib
import subprocess
import sys
from pathlib import Path

IS_KAGGLE = Path("/kaggle/working").exists()

if IS_KAGGLE:
    print("Kaggle environment detected. Syncing the remote environment...")

    # Dependecies not in the Kaggle's docker image
    extra_dependencies = ["segmentation-models-pytorch==0.4", "kornia==0.7", "jaxtyping==0.2"]

    print("Installing requirements...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *extra_dependencies]
    )

    importlib.invalidate_caches()

print("Remote environment sync complete.")


# =====================================================================
# LINTER & FORMATTER EXCEPTIONS
# =====================================================================
# DO NOT move the main package import to the top of this file. Doing so will
# cause stickytape to cluster third-party dependencies above the pip
# installer block, resulting in a remote boot-time ModuleNotFoundError.
# =====================================================================
# If using any import sorter add exceptions to this line as well

# isort: skip
# fmt: skip
from roofseg.pipeline import run_default_training_pipeline  # noqa: E402, I001


def main() -> None:
    run_default_training_pipeline()
    
if __name__ == "__main__":
    main()
