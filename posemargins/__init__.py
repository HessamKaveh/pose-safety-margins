"""posemargins: conformal safety margins for human keypoints."""
from .calibration import JOINTS, Calibration, cp_quantile
from .core import Person, SafetyMargins, available_calibrations, draw, to_metric

__version__ = "2.0.0"
__all__ = ["Calibration", "SafetyMargins", "Person", "draw", "to_metric", "cp_quantile", "available_calibrations",
           "JOINTS"]
