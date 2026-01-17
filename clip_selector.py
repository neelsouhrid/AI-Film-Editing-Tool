"""
Clip Selector Module
====================
Multi-factor AI video quality analysis for selecting best clips.
Uses YOLO for object detection, OpenCV for visual analysis, and librosa for audio.
"""

import cv2
import numpy as np
import os
import tempfile
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from ultralytics import YOLO

# Import audio analysis from our audio processor
from audio_processor import get_audio_energy_from_video


@dataclass
class ScoringWeights:
    """Weights for combining different quality scores."""
    visual: float = 0.25
    audio: float = 0.25
    content: float = 0.30
    motion: float = 0.20
    
    def validate(self) -> bool:
        """Ensure weights sum to 1.0."""
        total = self.visual + self.audio + self.content + self.motion
        return abs(total - 1.0) < 0.01


@dataclass
class AnalysisConfig:
    """Configuration for clip analysis."""
    sample_frames: int = 30  # Number of frames to sample
    yolo_model: str = "yolov8n.pt"  # YOLO model to use
    weights: ScoringWeights = field(default_factory=ScoringWeights)
    parallel_processing: bool = True
    max_workers: int = 4


# Cache for YOLO model
_yolo_model_cache: Dict[str, YOLO] = {}


def get_yolo_model(model_path: str = "yolov8n.pt") -> YOLO:
    """
    Get or load YOLO model with caching.
    
    Args:
        model_path: Path to YOLO model file
    
    Returns:
        Loaded YOLO model
    """
    global _yolo_model_cache
    
    if model_path not in _yolo_model_cache:
        print(f"Loading YOLO model: {model_path}...")
        _yolo_model_cache[model_path] = YOLO(model_path)
    
    return _yolo_model_cache[model_path]


def analyze_visual_quality(
    video_path: str,
    sample_frames: int = 30
) -> float:
    """
    Analyze visual quality (sharpness and brightness).
    
    Args:
        video_path: Path to video file
        sample_frames: Number of frames to sample
    
    Returns:
        Visual quality score (0-100)
    """
    if not os.path.exists(video_path):
        return 0.0
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return 0.0
    
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            return 0.0
        
        # Calculate frame skip to sample evenly
        skip = max(1, total_frames // sample_frames)
        
        sharpness_scores = []
        brightness_scores = []
        contrast_scores = []
        
        frame_count = 0
        sampled = 0
        
        while sampled < sample_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Skip frames to sample evenly
            if frame_count % skip != 0:
                continue
            
            sampled += 1
            
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Sharpness using Laplacian variance
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            sharpness = laplacian.var()
            sharpness_scores.append(sharpness)
            
            # Brightness (mean intensity)
            brightness = np.mean(gray)
            brightness_scores.append(brightness)
            
            # Contrast (standard deviation)
            contrast = np.std(gray)
            contrast_scores.append(contrast)
        
        if not sharpness_scores:
            return 0.0
        
        avg_sharpness = np.mean(sharpness_scores)
        avg_brightness = np.mean(brightness_scores)
        avg_contrast = np.mean(contrast_scores)
        
        # Normalize to 0-100 scale
        # Sharpness: typical range 0-1000, good videos ~200+
        sharpness_score = min(100, (avg_sharpness / 200) * 50)
        
        # Brightness: ideal around 128 (middle gray)
        brightness_penalty = abs(avg_brightness - 128) / 128
        brightness_score = (1 - brightness_penalty) * 30
        
        # Contrast: higher is better, typical range 30-80
        contrast_score = min(20, (avg_contrast / 60) * 20)
        
        total_score = sharpness_score + brightness_score + contrast_score
        
        return min(100, max(0, total_score))
        
    except Exception as e:
        print(f"Error analyzing visual quality: {e}")
        return 0.0
        
    finally:
        cap.release()


def analyze_content_with_yolo(
    video_path: str,
    sample_frames: int = 30,
    model_path: str = "yolov8n.pt"
) -> float:
    """
    Detect faces, people, and interesting objects using YOLO.
    
    Args:
        video_path: Path to video file
        sample_frames: Number of frames to sample
        model_path: Path to YOLO model
    
    Returns:
        Content score (0-100)
    """
    if not os.path.exists(video_path):
        return 0.0
    
    try:
        model = get_yolo_model(model_path)
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return 0.0
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            return 0.0
        
        skip = max(1, total_frames // sample_frames)
        
        detection_scores = []
        frame_count = 0
        sampled = 0
        
        # COCO classes of interest
        # 0: person, 1: bicycle, 2: car, 14: bird, 15: cat, 16: dog
        # Higher weight for people
        interest_weights = {
            0: 15,   # person (highest priority for film editing)
            1: 3,    # bicycle
            2: 3,    # car
            14: 5,   # bird
            15: 7,   # cat
            16: 7,   # dog
        }
        
        while sampled < sample_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            if frame_count % skip != 0:
                continue
            
            sampled += 1
            
            # Run YOLO detection
            results = model(frame, verbose=False)
            
            frame_score = 0
            for r in results[0].boxes:
                cls = int(r.cls)
                confidence = float(r.conf)
                
                # Add weighted score for interesting objects
                if cls in interest_weights:
                    frame_score += interest_weights[cls] * confidence
                else:
                    frame_score += 1 * confidence  # Small score for other objects
            
            detection_scores.append(frame_score)
        
        cap.release()
        
        if not detection_scores:
            return 0.0
        
        # Average and normalize
        avg_score = np.mean(detection_scores)
        
        # Normalize to 0-100 (assuming max ~50 points per frame is excellent)
        normalized = min(100, avg_score * 2)
        
        return float(normalized)
        
    except Exception as e:
        print(f"Error in YOLO content analysis: {e}")
        return 0.0


def analyze_motion(
    video_path: str,
    sample_frames: int = 30
) -> float:
    """
    Analyze motion using optical flow.
    Dynamic clips with movement score higher than static ones.
    
    Args:
        video_path: Path to video file
        sample_frames: Number of frames to analyze
    
    Returns:
        Motion score (0-100)
    """
    if not os.path.exists(video_path):
        return 0.0
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return 0.0
    
    try:
        ret, prev_frame = cap.read()
        if not ret:
            return 0.0
        
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 1:
            return 0.0
        
        skip = max(1, total_frames // sample_frames)
        
        motion_scores = []
        frame_count = 0
        sampled = 0
        
        while sampled < sample_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            if frame_count % skip != 0:
                continue
            
            sampled += 1
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate optical flow
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
            
            # Calculate magnitude of motion
            magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
            mean_motion = np.mean(magnitude)
            
            motion_scores.append(mean_motion)
            prev_gray = gray
        
        if not motion_scores:
            return 0.0
        
        avg_motion = np.mean(motion_scores)
        
        # Normalize to 0-100
        # Typical motion values: 0-5 (static), 5-20 (moderate), 20+ (high motion)
        normalized = min(100, avg_motion * 5)
        
        return float(normalized)
        
    except Exception as e:
        print(f"Error analyzing motion: {e}")
        return 0.0
        
    finally:
        cap.release()


def analyze_audio_quality(video_path: str) -> float:
    """
    Analyze audio quality for clip ranking.
    
    Args:
        video_path: Path to video file
    
    Returns:
        Audio quality score (0-100)
    """
    return get_audio_energy_from_video(video_path)


def analyze_clip_quality(
    video_path: str,
    weights: Optional[ScoringWeights] = None,
    sample_frames: int = 30,
    yolo_model: str = "yolov8n.pt",
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> Tuple[float, Dict[str, float]]:
    """
    Comprehensive multi-factor clip analysis.
    
    Args:
        video_path: Path to video file
        weights: Custom scoring weights (default: balanced)
        sample_frames: Number of frames to sample per analysis
        yolo_model: Path to YOLO model
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        Tuple of (final_score, breakdown_dict)
        - final_score: Weighted combined score (0-100)
        - breakdown_dict: Individual scores for each factor
    """
    if weights is None:
        weights = ScoringWeights()
    
    scores = {}
    
    if progress_callback:
        progress_callback("Analyzing visual quality...", 0.1)
    
    # 1. Visual quality (sharpness, brightness, contrast)
    scores['visual'] = analyze_visual_quality(video_path, sample_frames)
    
    if progress_callback:
        progress_callback("Analyzing audio quality...", 0.3)
    
    # 2. Audio energy
    scores['audio'] = analyze_audio_quality(video_path)
    
    if progress_callback:
        progress_callback("Running object detection...", 0.5)
    
    # 3. Content detection (YOLO)
    scores['content'] = analyze_content_with_yolo(video_path, sample_frames, yolo_model)
    
    if progress_callback:
        progress_callback("Analyzing motion...", 0.8)
    
    # 4. Motion analysis
    scores['motion'] = analyze_motion(video_path, sample_frames)
    
    # Calculate weighted final score
    final_score = (
        scores['visual'] * weights.visual +
        scores['audio'] * weights.audio +
        scores['content'] * weights.content +
        scores['motion'] * weights.motion
    )
    
    if progress_callback:
        progress_callback(f"Analysis complete: {final_score:.1f}/100", 1.0)
    
    return final_score, scores


def select_best_clips(
    video_paths: List[str],
    top_n: int = 10,
    weights: Optional[ScoringWeights] = None,
    sample_frames: int = 30,
    yolo_model: str = "yolov8n.pt",
    parallel: bool = True,
    max_workers: int = 4,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> List[Dict]:
    """
    Rank and select best clips from a list of videos.
    
    Args:
        video_paths: List of video file paths
        top_n: Number of top clips to return
        weights: Custom scoring weights
        sample_frames: Frames to sample per video
        yolo_model: Path to YOLO model
        parallel: Use parallel processing
        max_workers: Number of parallel workers
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        List of dicts sorted by score (highest first):
        [
            {
                'path': str,
                'score': float,
                'breakdown': {'visual': float, 'audio': float, ...},
                'rank': int
            },
            ...
        ]
    """
    if not video_paths:
        return []
    
    if weights is None:
        weights = ScoringWeights()
    
    # Pre-load YOLO model
    if progress_callback:
        progress_callback("Loading AI models...", 0.0)
    get_yolo_model(yolo_model)
    
    clip_scores = []
    total = len(video_paths)
    
    def analyze_single(args):
        idx, path = args
        try:
            score, breakdown = analyze_clip_quality(
                path,
                weights=weights,
                sample_frames=sample_frames,
                yolo_model=yolo_model
            )
            return {
                'path': path,
                'score': score,
                'breakdown': breakdown,
                'error': None
            }
        except Exception as e:
            return {
                'path': path,
                'score': 0.0,
                'breakdown': {'visual': 0, 'audio': 0, 'content': 0, 'motion': 0},
                'error': str(e)
            }
    
    if parallel and len(video_paths) > 1:
        # Parallel processing
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(analyze_single, (i, path)): i
                for i, path in enumerate(video_paths)
            }
            
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                clip_scores.append(result)
                completed += 1
                
                if progress_callback:
                    progress = completed / total
                    progress_callback(
                        f"Analyzed {completed}/{total}: {os.path.basename(result['path'])}",
                        progress
                    )
    else:
        # Sequential processing
        for i, path in enumerate(video_paths):
            if progress_callback:
                progress_callback(
                    f"Analyzing {i+1}/{total}: {os.path.basename(path)}",
                    i / total
                )
            
            result = analyze_single((i, path))
            clip_scores.append(result)
    
    # Sort by score (highest first)
    clip_scores.sort(key=lambda x: x['score'], reverse=True)
    
    # Add rank
    for i, clip in enumerate(clip_scores):
        clip['rank'] = i + 1
    
    if progress_callback:
        progress_callback(f"Selected top {min(top_n, len(clip_scores))} clips", 1.0)
    
    return clip_scores[:top_n]


def get_clip_analysis_summary(clips: List[Dict]) -> str:
    """
    Generate a text summary of clip analysis results.
    
    Args:
        clips: List of analyzed clip dicts from select_best_clips()
    
    Returns:
        Formatted summary string
    """
    if not clips:
        return "No clips analyzed."
    
    lines = ["📊 CLIP ANALYSIS RESULTS", "=" * 50, ""]
    
    for clip in clips:
        path = os.path.basename(clip['path'])
        score = clip['score']
        breakdown = clip['breakdown']
        rank = clip.get('rank', 0)
        
        lines.append(f"#{rank}: {path}")
        lines.append(f"   Overall Score: {score:.1f}/100")
        lines.append(f"   Visual: {breakdown['visual']:.1f} | Audio: {breakdown['audio']:.1f}")
        lines.append(f"   Content: {breakdown['content']:.1f} | Motion: {breakdown['motion']:.1f}")
        
        if clip.get('error'):
            lines.append(f"   ⚠️ Error: {clip['error']}")
        
        lines.append("")
    
    # Add statistics
    scores = [c['score'] for c in clips]
    lines.append("-" * 50)
    lines.append(f"Average Score: {np.mean(scores):.1f}")
    lines.append(f"Best Score: {np.max(scores):.1f}")
    lines.append(f"Score Range: {np.min(scores):.1f} - {np.max(scores):.1f}")
    
    return "\n".join(lines)