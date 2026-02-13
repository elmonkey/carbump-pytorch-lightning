# Data paths: set via environment (INPUT_ANNOTATIONS_DIRECTORY, INPUT_VIDEOS_DIRECTORY, OUTPUT_DIRECTORY)
# or pass at runtime (e.g. train.py --annotations_dir ... --videos_dir ... --output_dir ...).
from config import cfg

# For backward compatibility: single "root" is annotations dir when both point to same parent.
data_root_dir = cfg.INPUT_ANNOTATIONS_DIRECTORY
