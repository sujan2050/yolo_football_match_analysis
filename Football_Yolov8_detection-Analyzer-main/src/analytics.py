"""
Analytics Module for Football Video Analysis
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from scipy.spatial import distance
from . import config
from .utils import transform_points_to_pitch, calculate_homography


class FootballAnalytics:
    """Analytics engine for football video analysis."""
    
    def __init__(self, fps: float, homography_matrix: Optional[np.ndarray] = None):
        """
        Initialize analytics engine.
        
        Args:
            fps: Frames per second of the video
            homography_matrix: Optional homography matrix for pitch transformation
        """
        self.fps = fps
        self.homography_matrix = homography_matrix
        self.detections_data = []
    
    def add_detection(self, frame: int, obj_type: str, player_id: Optional[int],
                     team: Optional[str], video_pos: Tuple[int, int], 
                     bbox: Tuple[int, int, int, int]):
        """
        Add a detection to the analytics data.
        
        Args:
            frame: Frame index
            obj_type: Type of object ('player', 'ball', etc.)
            player_id: Player ID (None for non-players)
            team: Team label (None for non-players)
            video_pos: Position in video coordinates (x, y)
            bbox: Bounding box (x1, y1, x2, y2)
        """
        detection = {
            'frame': frame,
            'type': obj_type,
            'player_id': player_id,
            'team': team,
            'video_pos_x': video_pos[0],
            'video_pos_y': video_pos[1],
            'bbox': bbox
        }
        
        # Add pitch coordinates if homography is available
        if self.homography_matrix is not None:
            pitch_pos = transform_points_to_pitch(
                np.array([video_pos]), 
                self.homography_matrix
            )[0]
            detection['pitch_x'] = pitch_pos[0]
            detection['pitch_y'] = pitch_pos[1]
        
        self.detections_data.append(detection)
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        Convert detections data to pandas DataFrame.
        
        Returns:
            DataFrame with all detections
        """
        return pd.DataFrame(self.detections_data)
    
    def calculate_possession(self, df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Calculate ball possession percentage for each team.
        
        Args:
            df: Optional DataFrame (uses internal data if None)
            
        Returns:
            Dictionary with possession percentages
        """
        if df is None:
            df = self.get_dataframe()
        
        possession_frames = []
        total_frames_processed = 0
        
        for frame, group in df.groupby('frame'):
            ball_data = group[group['type'] == 'ball']
            player_data = group[group['type'] == 'player']
            
            if ball_data.empty or player_data.empty:
                continue
            
            total_frames_processed += 1
            
            # Get ball position
            if 'pitch_x' in ball_data.columns:
                ball_pos = (ball_data.iloc[0]['pitch_x'], ball_data.iloc[0]['pitch_y'])
                player_positions = player_data[['pitch_x', 'pitch_y']].values
            else:
                ball_pos = (ball_data.iloc[0]['video_pos_x'], ball_data.iloc[0]['video_pos_y'])
                player_positions = player_data[['video_pos_x', 'video_pos_y']].values
            
            # Find closest player
            distances = distance.cdist([ball_pos], player_positions)
            closest_player_index = np.argmin(distances)
            
            # Check if within possession threshold
            if np.min(distances) < config.POSSESSION_THRESHOLD:
                possessing_team = player_data.iloc[closest_player_index]['team']
                possession_frames.append(possessing_team)
        
        # Calculate percentages
        if total_frames_processed > 0:
            team_a_frames = possession_frames.count('Team A')
            team_b_frames = possession_frames.count('Team B')
            
            return {
                'Team A': (team_a_frames / total_frames_processed) * 100,
                'Team B': (team_b_frames / total_frames_processed) * 100,
                'total_frames': total_frames_processed
            }
        else:
            return {'Team A': 0, 'Team B': 0, 'total_frames': 0}
    
    def calculate_speed_and_distance(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Calculate player speed and distance covered.
        
        Args:
            df: Optional DataFrame (uses internal data if None)
            
        Returns:
            DataFrame with speed and distance columns
        """
        if df is None:
            df = self.get_dataframe()
        
        # Filter only players
        df_players = df[df['type'] == 'player'].copy()
        
        if df_players.empty:
            return df
        
        # Sort by player_id and frame
        df_sorted = df_players.sort_values(by=['player_id', 'frame'])
        
        # Determine coordinate columns
        if 'pitch_x' in df_sorted.columns:
            x_col, y_col = 'pitch_x', 'pitch_y'
        else:
            x_col, y_col = 'video_pos_x', 'video_pos_y'
        
        # Calculate displacement
        df_sorted['dx'] = df_sorted.groupby('player_id')[x_col].diff()
        df_sorted['dy'] = df_sorted.groupby('player_id')[y_col].diff()
        
        # Calculate distance
        df_sorted['distance'] = np.sqrt(df_sorted['dx']**2 + df_sorted['dy']**2)
        df_sorted['distance'] = df_sorted['distance'].fillna(0)
        
        # Calculate speed (distance per frame * fps)
        df_sorted['speed'] = df_sorted['distance'] * self.fps
        
        # Calculate cumulative distance
        df_sorted['cumulative_distance'] = df_sorted.groupby('player_id')['distance'].cumsum()
        
        return df_sorted
    
    def get_player_statistics(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Get per-player statistics.
        
        Args:
            df: Optional DataFrame with speed/distance (uses internal data if None)
            
        Returns:
            DataFrame with player statistics
        """
        if df is None:
            df = self.calculate_speed_and_distance()
        
        if df.empty:
            return pd.DataFrame()
        
        player_stats = df.groupby('player_id').agg(
            total_distance=('cumulative_distance', 'max'),
            average_speed=('speed', 'mean'),
            max_speed=('speed', 'max'),
            team=('team', 'first')
        ).reset_index()
        
        return player_stats
    
    def identify_passes(self, df: Optional[pd.DataFrame] = None) -> List[Tuple]:
        """
        Identify passes between players of the same team.
        
        Args:
            df: Optional DataFrame (uses internal data if None)
            
        Returns:
            List of pass tuples (passer_id, receiver_id, passer_pos, receiver_pos, team)
        """
        if df is None:
            df = self.get_dataframe()
        
        # Add possession information
        df_with_possession = df.copy()
        possessing_player_id = []
        
        for frame, group in df_with_possession.groupby('frame'):
            ball_data = group[group['type'] == 'ball']
            player_data = group[group['type'] == 'player']
            
            frame_possessor = None
            if not ball_data.empty and not player_data.empty:
                # Determine coordinate columns
                if 'pitch_x' in ball_data.columns:
                    ball_pos = (ball_data.iloc[0]['pitch_x'], ball_data.iloc[0]['pitch_y'])
                    player_positions = player_data[['pitch_x', 'pitch_y']].values
                else:
                    ball_pos = (ball_data.iloc[0]['video_pos_x'], ball_data.iloc[0]['video_pos_y'])
                    player_positions = player_data[['video_pos_x', 'video_pos_y']].values
                
                distances = distance.cdist([ball_pos], player_positions)
                
                if np.min(distances) < config.POSSESSION_THRESHOLD:
                    closest_player_index = np.argmin(distances)
                    frame_possessor = player_data.iloc[closest_player_index]['player_id']
            
            possessing_player_id.extend([frame_possessor] * len(group))
        
        df_with_possession['possessor_id'] = possessing_player_id
        
        # Identify passes
        passes = []
        df_sorted = df_with_possession.sort_values(by='frame')
        possession_frames = df_sorted[df_sorted['possessor_id'].notna()].copy()
        
        possession_frames['prev_possessor_id'] = possession_frames['possessor_id'].shift(1)
        possession_frames['prev_frame'] = possession_frames['frame'].shift(1)
        
        for index, row in possession_frames.iterrows():
            if pd.notna(row['prev_possessor_id']) and row['possessor_id'] != row['prev_possessor_id']:
                current_possessor_id = row['possessor_id']
                previous_possessor_id = row['prev_possessor_id']
                current_frame = row['frame']
                previous_frame = row['prev_frame']
                
                # Get teams
                current_team = df_sorted[(df_sorted['frame'] == current_frame) & 
                                        (df_sorted['player_id'] == current_possessor_id)]['team'].iloc[0]
                previous_team = df_sorted[(df_sorted['frame'] == previous_frame) & 
                                         (df_sorted['player_id'] == previous_possessor_id)]['team'].iloc[0]
                
                # Same team pass
                if current_team == previous_team:
                    # Get positions
                    if 'pitch_x' in df_sorted.columns:
                        passer_pos = df_sorted[(df_sorted['frame'] == previous_frame) & 
                                              (df_sorted['player_id'] == previous_possessor_id)][['pitch_x', 'pitch_y']].iloc[0].values
                        receiver_pos = df_sorted[(df_sorted['frame'] == current_frame) & 
                                               (df_sorted['player_id'] == current_possessor_id)][['pitch_x', 'pitch_y']].iloc[0].values
                    else:
                        passer_pos = df_sorted[(df_sorted['frame'] == previous_frame) & 
                                              (df_sorted['player_id'] == previous_possessor_id)][['video_pos_x', 'video_pos_y']].iloc[0].values
                        receiver_pos = df_sorted[(df_sorted['frame'] == current_frame) & 
                                                (df_sorted['player_id'] == current_possessor_id)][['video_pos_x', 'video_pos_y']].iloc[0].values
                    
                    # Filter by minimum pass distance
                    if np.linalg.norm(passer_pos - receiver_pos) > config.MIN_PASS_DISTANCE:
                        passes.append((previous_possessor_id, current_possessor_id, 
                                     passer_pos, receiver_pos, current_team))
        
        return passes

