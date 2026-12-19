"""Experiment scaffolding for the portfolio project."""

import sys

# Keep historical imports and python -m commands working without duplicate source trees.
from . import adversarial_training as b_level, attack_analysis as c_level

sys.modules[__name__ + ".b_level"] = b_level
sys.modules[__name__ + ".c_level"] = c_level
