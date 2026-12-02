import os
import warnings

warnings.filterwarnings("ignore")

# Must be set before `app` is imported (settings are read at import time).
os.environ["LOG_LEVEL"] = "WARNING"
