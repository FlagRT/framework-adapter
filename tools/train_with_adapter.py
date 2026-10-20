"""Source-checkout compatibility entry; installed users use flagrt_adapter.train_cli."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from flagrt_adapter.train_cli import main

if __name__ == '__main__':
    main()
