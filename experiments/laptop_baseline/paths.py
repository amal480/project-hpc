"""Where the data lives, so the same scripts run on the laptop and on the DGX.

ROOT is the folder that holds annotations/, videos/, weights/, features/ and runs/.
  1. $TTA_ROOT, if set
  2. <project root>/data (root = folder with SPEC.md), if it has annotations/   (DGX)
  3. D:/TTA                                                (laptop)
"""
import os

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_d, "SPEC.md")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
_LOCAL = os.path.join(_d, "data")

ROOT = (os.environ.get("TTA_ROOT")
        or (_LOCAL if os.path.isdir(os.path.join(_LOCAL, "annotations")) else "D:/TTA"))
