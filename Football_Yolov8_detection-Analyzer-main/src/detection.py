"""
YOLO Detection Module for Football Video Analysis
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from ultralytics import YOLO
from tqdm import tqdm
from . import config
from .utils import get_video_properties, crop_player_image


class FootballDetector:
    """YOLO-based detector for football players, ball, and other objects."""
    
    def __init__(self, model_path: str = None, confidence: float = None, device: str = None):
        """
        Initialize the detector.
        
        Args:
            model_path: Path to YOLO model file
            confidence: Confidence threshold for detection
            device: Device to use ('cuda' or 'cpu')
        """
        self.model_path = model_path or config.MODEL_PATH
        self.confidence = confidence or config.DEFAULT_CONFIDENCE
        self.device = device or config.DEVICE
        
        # Load YOLO model
        self.model = YOLO(self.model_path)
        print(f"✅ Model loaded: {self.model_path}")
    
    def detect_frame(self, frame: np.ndarray, verbose: bool = False) -> Dict:
        """
        Detect objects in a single frame.
        
        Args:
            frame: Input frame
            verbose: Whether to print detection info
            
        Returns:
            Dictionary with detection results
        """
        results = self.model(frame, verbose=verbose, conf=self.confidence)
        
        detections = {
            'boxes': [],
            'classes': [],
            'labels': [],
            'confidences': []
        }
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            names = results[0].names
            
            for box, cls, conf in zip(boxes, classes, confs):
                detections['boxes'].append(box.astype(int))
                detections['classes'].append(int(cls))
                detections['labels'].append(names[int(cls)])
                detections['confidences'].append(float(conf))
        
        return detections
    
    def detect_video(self, video_path: str, output_path: str = None, 
                     save_annotated: bool = True) -> List[Dict]:
        """
        Detect objects in entire video.
        
        Args:
            video_path: Path to input video
            output_path: Path to save annotated video
            save_annotated: Whether to save annotated video
            
        Returns:
            List of detection results for each frame
        """
        # Get video properties
        props = get_video_properties(video_path)
        fps = props['fps']
        width = props['width']
        height = props['height']
        frame_count = props['frame_count']
        
        print(f"🎞️ Video info: {frame_count} frames, {fps:.2f} fps, {width}x{height}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        all_detections = []
        
        # Setup video writer if saving
        out = None
        if save_annotated:
            if output_path is None:
                output_path = f"{config.OUTPUT_DIR}/output_detected.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process each frame
        for frame_idx in tqdm(range(frame_count), desc="Detecting"):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            detections = self.detect_frame(frame, verbose=False)
            detections['frame'] = frame_idx
            all_detections.append(detections)
            
            # Draw detections if saving
            if save_annotated:
                annotated_frame = self._draw_detections(frame, detections)
                out.write(annotated_frame)
        
        cap.release()
        if out is not None:
            out.release()
            print(f"✅ Annotated video saved: {output_path}")
        
        return all_detections
    
    def _draw_detections(self, frame: np.ndarray, detections: Dict) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        annotated = frame.copy()
        
        for box, label in zip(detections['boxes'], detections['labels']):
            x1, y1, x2, y2 = box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, label, (x1, y1 - 10),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return annotated
    
    def extract_player_crops(self, frame: np.ndarray, detections: Dict) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Extract player crops from frame based on detections.
        
        Args:
            frame: Input frame
            detections: Detection results
            
        Returns:
            List of (crop, bbox) tuples
        """
        player_crops = []
        
        for box, label in zip(detections['boxes'], detections['labels']):
            if label.lower() == "player":
                x1, y1, x2, y2 = box
                crop = crop_player_image(frame, (x1, y1, x2, y2))
                if crop.size > 0:
                    player_crops.append((crop, (x1, y1, x2, y2)))
        
        return player_crops
    
    def sample_frames_for_training(self, video_path: str, num_samples: int = 100) -> List[Tuple[int, np.ndarray, Dict]]:
        """
        Sample random frames from video for team classifier training.
        
        Args:
            video_path: Path to video file
            num_samples: Number of frames to sample
            
        Returns:
            List of (frame_idx, frame, detections) tuples
        """
        import random
        
        props = get_video_properties(video_path)
        frame_count = props['frame_count']
        
        # Sample random frame indices
        sample_indices = random.sample(range(frame_count), min(num_samples, frame_count))
        
        cap = cv2.VideoCapture(video_path)
        samples = []
        
        for frame_idx in tqdm(sample_indices, desc="Sampling frames"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            detections = self.detect_frame(frame, verbose=False)
            samples.append((frame_idx, frame, detections))
        
        cap.release()
        return samples

