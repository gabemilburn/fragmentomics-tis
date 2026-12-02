"""Phase I metric definitions (top-1, macro-F1, balanced accuracy, top-2, macro one-vs-rest AUROC), reused unchanged."""
from . import data  # noqa: F401  (puts phase1 on sys.path)
from p1.metrics import scores  # noqa: E402,F401
