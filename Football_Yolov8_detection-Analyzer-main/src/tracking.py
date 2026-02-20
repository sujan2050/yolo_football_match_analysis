"""
Player Tracking and Label Smoothing Module
"""
import numpy as np
from collections import deque
from typing import Tuple, Dict, Optional
from . import config


class PlayerTracker:
    """Tracks players across frames and smooths team labels."""
    
    def __init__(self, max_distance: int = None, frame_memory: int = None, 
                 smooth_window: int = None):
        """
        Initialize player tracker.
        
        Args:
            max_distance: Maximum distance in pixels to match same player
            frame_memory: Number of frames to remember for tracking
            smooth_window: Number of frames for label smoothing
        """
        self.max_distance = max_distance or config.MAX_DISTANCE
        self.frame_memory = frame_memory or config.FRAME_MEMORY
        self.smooth_window = smooth_window or config.SMOOTH_WINDOW
        
        # Dictionary: player_id -> [last_frame, position, label_buffer]
        self.label_memory: Dict[int, list] = {}
        self.next_player_id = 0
    
    def get_smooth_label(self, center: Tuple[int, int], current_label: str, 
                        frame_index: int) -> Tuple[str, int]:
        """
        Get smoothed team label for a player at given position.
        Uses spatial proximity + label history.
        
        Args:
            center: Center position (x, y) of player
            current_label: Current team label ("Team A" or "Team B")
            frame_index: Current frame index
            
        Returns:
            Tuple of (smoothed_label, player_id)
        """
        x, y = center
        best_match_id = None
        min_dist = self.max_distance
        
        # Clean up old entries
        for player_id in list(self.label_memory.keys()):
            last_frame, _, _ = self.label_memory[player_id]
            if frame_index - last_frame > self.frame_memory:
                del self.label_memory[player_id]
        
        # Find closest matching player
        for player_id, (last_frame, pos, buffer) in self.label_memory.items():
            px, py = pos
            dist = np.hypot(px - x, py - y)
            
            if dist < min_dist:
                min_dist = dist
                best_match_id = player_id
        
        # Update or create entry
        if best_match_id is not None:
            # Update existing player
            self.label_memory[best_match_id][0] = frame_index
            self.label_memory[best_match_id][1] = (x, y)
            self.label_memory[best_match_id][2].append(current_label)
            
            buffer = self.label_memory[best_match_id][2]
            # Get most common label from buffer
            most_common = max(set(buffer), key=buffer.count)
            return most_common, best_match_id
        else:
            # New player
            new_id = self.next_player_id
            self.next_player_id += 1
            self.label_memory[new_id] = [
                frame_index,
                (x, y),
                deque([current_label], maxlen=self.smooth_window)
            ]
            return current_label, new_id
    
    def reset(self):
        """Reset tracker state."""
        self.label_memory.clear()
        self.next_player_id = 0
    
    def get_tracked_players(self) -> Dict:
        """
        Get current state of tracked players.
        
        Returns:
            Dictionary of tracked players
        """
        return self.label_memory.copy()

