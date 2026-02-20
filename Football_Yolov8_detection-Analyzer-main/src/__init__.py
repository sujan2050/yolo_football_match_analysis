"""
Football YOLO Analysis Package
"""
__version__ = "1.0.0"

from .detection import FootballDetector
from .team_classification import ColorBasedTeamClassifier, VisionBasedTeamClassifier
from .tracking import PlayerTracker
from .analytics import FootballAnalytics
from .visualization import FootballVisualizer

__all__ = [
    'FootballDetector',
    'ColorBasedTeamClassifier',
    'VisionBasedTeamClassifier',
    'PlayerTracker',
    'FootballAnalytics',
    'FootballVisualizer'
]

