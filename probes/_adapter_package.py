"""Source-tree bootstrap; installed clients import flagrt_adapter directly."""
from pathlib import Path
import os
import sys

source = str(Path(__file__).resolve().parents[1] / "src")
if os.environ.get("FLAGRT_ADAPTER_INSTALLED_ONLY") == "1":
    import flagrt_adapter
    expected = Path(os.environ["FLAGRT_ADAPTER_INSTALL_ROOT"]).resolve()
    if expected not in Path(flagrt_adapter.__file__).resolve().parents:
        raise RuntimeError("Tests must import the installed wheel, not the source tree")
elif source not in sys.path:
    sys.path.insert(0, source)
