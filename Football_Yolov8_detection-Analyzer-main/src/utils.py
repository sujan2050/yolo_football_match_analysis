"""
Utility functions for Football YOLO Analysis
"""
import cv2
import numpy as np
from typing import List, Tuple, Any
import supervision as sv


def create_batches(data: List[Any], batch_size: int) -> List[List[Any]]:
    """Split data into batches of specified size."""
    return [data[i:i + batch_size] for i in range(0, len(data), batch_size)]


def get_video_properties(video_path: str) -> dict:
    """
    Get video properties (fps, width, height, frame_count).
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    properties = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    }
    
    cap.release()
    return properties


def crop_player_image(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Crop player image from frame using bounding box.
    
    Args:
        frame: Input frame
        bbox: Bounding box (x1, y1, x2, y2)
        
    Returns:
        Cropped image
    """
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    return crop


def get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """
    Get center point of bounding box.
    
    Args:
        bbox: Bounding box (x1, y1, x2, y2)
        
    Returns:
        Center point (cx, cy)
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def get_player_feet_position(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """
    Get bottom-center position of player (feet position).
    
    Args:
        bbox: Bounding box (x1, y1, x2, y2)
        
    Returns:
        Feet position (x, y)
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, y2)


def calculate_homography(frame_points: np.ndarray, template_points: np.ndarray) -> np.ndarray:
    """
    Calculate homography matrix from frame points to template points.
    
    Args:
        frame_points: 4 points from video frame (Nx2 array)
        template_points: 4 corresponding points from template (Nx2 array)
        
    Returns:
        Homography matrix (3x3)
    """
    H, _ = cv2.findHomography(frame_points, template_points)
    return H


def transform_points_to_pitch(points: np.ndarray, homography_matrix: np.ndarray) -> np.ndarray:
    """
    Transform points from video coordinates to pitch coordinates.
    
    Args:
        points: Points in video coordinates (Nx2 array)
        homography_matrix: Homography matrix (3x3)
        
    Returns:
        Transformed points in pitch coordinates (Nx2 array)
    """
    if len(points) == 0:
        return np.array([])
    
    points_reshaped = points.astype(np.float32).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(points_reshaped, homography_matrix)
    return transformed.reshape(-1, 2)


def filter_valid_crops(crops: List[np.ndarray], min_area: int = 1000) -> List[np.ndarray]:
    """
    Filter out crops that are too small.
    
    Args:
        crops: List of cropped images
        min_area: Minimum area threshold
        
    Returns:
        Filtered list of crops
    """
    valid_crops = []
    for crop in crops:
        if crop.size > 0 and (crop.shape[0] * crop.shape[1]) > min_area:
            valid_crops.append(crop)
    return valid_crops

