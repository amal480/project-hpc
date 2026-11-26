"""Where the data lives, so the same scripts run on the laptop and on the DGX.

ROOT is the folder that holds annotations/, videos/, weights/, features/ and runs/.
  1. $TTA_ROOT, if set
  2. tta/data next to this repo, if it has annotations/   (DGX, or an SSD copy)
  3. D:/TTA                                                (laptop)
"""
import os

_LOCAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

ROOT = (os.environ.get("TTA_ROOT")
        or (_LOCAL if os.path.isdir(os.path.join(_LOCAL, "annotations")) else "D:/TTA"))
