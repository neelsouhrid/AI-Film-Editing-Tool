"""
Audio Processor Module
======================
Handles audio analysis, silence detection, and removal from videos.
Uses pydub for silence detection and librosa for audio energy analysis.
"""

from pydub import AudioSegment
from pydub.silence import detect_nonsilent
import librosa
import numpy as np
import tempfile
import os
from typing import List, Tuple, Optional, Callable, Dict
from dataclasses import dataclass


@dataclass
class AudioProcessingConfig:
    """Configuration for audio processing parameters."""
    silence_thresh: int = -40  # dB threshold for silence
    min_silence_len: int = 500  # Minimum silence length in ms
    keep_silence: int = 100  # Padding to keep around speech segments (ms)
    seek_step: int = 10  # Step size for silence detection (ms)


def detect_speech_segments(
    audio_path: str,
    silence_thresh: int = -40,
    min_silence_len: int = 500,
    keep_silence: int = 100,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> List[Tuple[int, int]]:
    """
    Detect speech vs silence in audio.
    
    Args:
        audio_path: Path to audio file
        silence_thresh: Silence threshold in dB (default: -40)
        min_silence_len: Minimum silence length in ms to consider (default: 500)
        keep_silence: Padding to keep around speech segments in ms (default: 100)
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        List of tuples [(start_ms, end_ms), ...] representing non-silent segments
    
    Raises:
        FileNotFoundError: If audio file doesn't exist
        ValueError: If audio file is empty or invalid
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    if progress_callback:
        progress_callback("Loading audio file...", 0.1)
    
    try:
        audio = AudioSegment.from_file(audio_path)
    except Exception as e:
        raise ValueError(f"Failed to load audio file: {e}")
    
    if len(audio) == 0:
        raise ValueError("Audio file is empty")
    
    if progress_callback:
        progress_callback("Detecting speech segments...", 0.3)
    
    # Detect non-silent chunks
    nonsilent_ranges = detect_nonsilent(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh,
        seek_step=10
    )
    
    if not nonsilent_ranges:
        # If no speech detected, return the entire audio
        if progress_callback:
            progress_callback("No clear speech segments detected, using full audio", 1.0)
        return [(0, len(audio))]
    
    # Add padding around speech segments
    padded_ranges = []
    for start, end in nonsilent_ranges:
        padded_start = max(0, start - keep_silence)
        padded_end = min(len(audio), end + keep_silence)
        padded_ranges.append((padded_start, padded_end))
    
    # Merge overlapping segments
    merged_ranges = merge_overlapping_segments(padded_ranges)
    
    if progress_callback:
        progress_callback(f"Found {len(merged_ranges)} speech segments", 1.0)
    
    return merged_ranges


def merge_overlapping_segments(segments: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merge overlapping or adjacent segments.
    
    Args:
        segments: List of (start, end) tuples
    
    Returns:
        List of merged segments
    """
    if not segments:
        return []
    
    # Sort by start time
    sorted_segments = sorted(segments, key=lambda x: x[0])
    merged = [sorted_segments[0]]
    
    for current_start, current_end in sorted_segments[1:]:
        last_start, last_end = merged[-1]
        
        # If current segment overlaps or is adjacent to last segment
        if current_start <= last_end:
            # Extend the last segment
            merged[-1] = (last_start, max(last_end, current_end))
        else:
            merged.append((current_start, current_end))
    
    return merged


def remove_silence_from_video(
    video_path: str,
    output_path: str,
    silence_thresh: int = -40,
    min_silence_len: int = 500,
    keep_silence: int = 100,
    quality_preset: str = "medium",
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> str:
    """
    Remove silent portions from video.
    
    Args:
        video_path: Path to input video
        output_path: Path for output video
        silence_thresh: Silence threshold in dB
        min_silence_len: Minimum silence length in ms
        keep_silence: Padding around speech in ms
        quality_preset: Output quality - 'ultra', 'high', 'medium', 'low', 'tiny'
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        Path to output video
    
    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video has no audio or is invalid
        RuntimeError: If video processing fails
    """
    from moviepy.editor import VideoFileClip, concatenate_videoclips
    
    # Quality preset to CRF mapping (lower CRF = higher quality)
    quality_crf = {
        'ultra': '0',      # Lossless
        'high': '18',      # Professional quality
        'medium': '23',    # Good balance (default)
        'low': '28',       # Smaller file
        'tiny': '35'       # Smallest file
    }
    crf_value = quality_crf.get(quality_preset.lower(), '23')
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    if progress_callback:
        progress_callback("Loading video...", 0.05)
    
    video = None
    temp_audio_path = None
    
    try:
        video = VideoFileClip(video_path)
        
        if video.audio is None:
            raise ValueError("Video has no audio track")
        
        if progress_callback:
            progress_callback("Extracting audio...", 0.1)
        
        # Use temp file for audio extraction
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_audio_path = temp_file.name
        
        video.audio.write_audiofile(
            temp_audio_path,
            verbose=False,
            logger=None
        )
        
        if progress_callback:
            progress_callback("Detecting speech segments...", 0.2)
        
        speech_segments = detect_speech_segments(
            temp_audio_path,
            silence_thresh=silence_thresh,
            min_silence_len=min_silence_len,
            keep_silence=keep_silence
        )
        
        if progress_callback:
            progress_callback(f"Cutting {len(speech_segments)} segments...", 0.4)
        
        # Cut video into speech-only clips
        clips = []
        total_segments = len(speech_segments)
        
        for i, (start_ms, end_ms) in enumerate(speech_segments):
            start_sec = start_ms / 1000.0
            end_sec = end_ms / 1000.0
            
            # Ensure we don't exceed video duration
            start_sec = max(0, min(start_sec, video.duration - 0.1))
            end_sec = min(end_sec, video.duration)
            
            if end_sec > start_sec:
                clips.append(video.subclip(start_sec, end_sec))
                
                if progress_callback:
                    progress = 0.4 + (0.4 * (i + 1) / total_segments)
                    progress_callback(f"Processing segment {i+1}/{total_segments}", progress)
        
        if not clips:
            raise RuntimeError("No valid speech segments found")
        
        if progress_callback:
            progress_callback("Concatenating clips...", 0.8)
        
        # Concatenate all speech clips
        if len(clips) == 1:
            final_video = clips[0]
        else:
            final_video = concatenate_videoclips(clips, method="compose")
        
        if progress_callback:
            progress_callback("Writing output video...", 0.85)
        
        # Get source video properties to preserve resolution
        source_fps = video.fps if video.fps else 30
        source_size = (video.w, video.h) if video.w and video.h else None
        
        # Write output with quality settings and preserved resolution
        write_params = {
            'codec': 'libx264',
            'audio_codec': 'aac',
            'fps': source_fps,
            'preset': 'medium',
            'ffmpeg_params': ['-crf', crf_value],
            'verbose': False,
            'logger': None
        }
        
        # Preserve original resolution if available
        if source_size:
            write_params['bitrate'] = None  # Let CRF control quality
        
        final_video.write_videofile(output_path, **write_params)
        
        # Clean up clips
        for clip in clips:
            clip.close()
        final_video.close()
        
        if progress_callback:
            progress_callback("Complete!", 1.0)
        
        return output_path
        
    except Exception as e:
        raise RuntimeError(f"Failed to process video: {e}")
        
    finally:
        # Clean up
        if video:
            video.close()
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.unlink(temp_audio_path)
            except:
                pass


def get_audio_energy(audio_path: str) -> float:
    """
    Analyze audio energy for clip ranking.
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Normalized energy score (0-100)
    """
    if not os.path.exists(audio_path):
        return 0.0
    
    try:
        y, sr = librosa.load(audio_path, sr=None, duration=60)  # Limit to 60s for speed
        
        if len(y) == 0:
            return 0.0
        
        # Calculate RMS energy
        rms = librosa.feature.rms(y=y)
        mean_energy = np.mean(rms)
        
        # Normalize to 0-100 scale (assuming typical RMS values)
        normalized = min(100.0, float(mean_energy) * 500)
        
        return normalized
        
    except Exception as e:
        print(f"Error analyzing audio energy: {e}")
        return 0.0


def get_audio_energy_from_video(video_path: str) -> float:
    """
    Extract and analyze audio energy from a video file.
    
    Args:
        video_path: Path to video file
    
    Returns:
        Normalized energy score (0-100)
    """
    from moviepy.editor import VideoFileClip
    
    if not os.path.exists(video_path):
        return 0.0
    
    temp_audio_path = None
    video = None
    
    try:
        video = VideoFileClip(video_path)
        
        if video.audio is None:
            return 0.0
        
        # Use temp file for audio extraction
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_audio_path = temp_file.name
        
        video.audio.write_audiofile(
            temp_audio_path,
            verbose=False,
            logger=None
        )
        
        energy = get_audio_energy(temp_audio_path)
        
        return energy
        
    except Exception as e:
        print(f"Error extracting audio from video: {e}")
        return 0.0
        
    finally:
        if video:
            video.close()
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.unlink(temp_audio_path)
            except:
                pass


def analyze_audio_properties(audio_path: str) -> Dict[str, float]:
    """
    Comprehensive audio analysis for clip scoring.
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Dictionary with audio properties:
        - energy: Overall RMS energy (0-100)
        - speech_ratio: Ratio of speech to total duration (0-1)
        - dynamic_range: Audio dynamic range
        - peak_level: Peak audio level
    """
    properties = {
        'energy': 0.0,
        'speech_ratio': 0.0,
        'dynamic_range': 0.0,
        'peak_level': 0.0
    }
    
    if not os.path.exists(audio_path):
        return properties
    
    try:
        # Load audio
        y, sr = librosa.load(audio_path, sr=None, duration=60)
        
        if len(y) == 0:
            return properties
        
        # Energy
        rms = librosa.feature.rms(y=y)
        properties['energy'] = min(100.0, float(np.mean(rms)) * 500)
        
        # Peak level
        properties['peak_level'] = float(np.max(np.abs(y)))
        
        # Dynamic range (difference between loud and quiet parts)
        if len(rms[0]) > 0:
            properties['dynamic_range'] = float(np.max(rms) - np.min(rms)) * 100
        
        # Speech ratio (using pydub for silence detection)
        audio = AudioSegment.from_file(audio_path)
        total_duration = len(audio)
        
        if total_duration > 0:
            nonsilent = detect_nonsilent(audio, min_silence_len=300, silence_thresh=-40)
            speech_duration = sum(end - start for start, end in nonsilent)
            properties['speech_ratio'] = speech_duration / total_duration
        
        return properties
        
    except Exception as e:
        print(f"Error analyzing audio properties: {e}")
        return properties


# Convenience function for batch processing
def batch_remove_silence(
    video_paths: List[str],
    output_dir: str,
    silence_thresh: int = -40,
    min_silence_len: int = 500,
    quality_preset: str = "medium",
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> List[Dict[str, str]]:
    """
    Remove silence from multiple videos.
    
    Args:
        video_paths: List of input video paths
        output_dir: Directory for output videos
        silence_thresh: Silence threshold in dB
        min_silence_len: Minimum silence length in ms
        quality_preset: Output quality - 'ultra', 'high', 'medium', 'low', 'tiny'
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        List of dicts with 'input', 'output', 'status', 'error' keys
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []
    total = len(video_paths)
    
    for i, video_path in enumerate(video_paths):
        base_name = os.path.basename(video_path)
        name, ext = os.path.splitext(base_name)
        output_path = os.path.join(output_dir, f"{name}_trimmed{ext}")
        
        result = {
            'input': video_path,
            'output': output_path,
            'status': 'pending',
            'error': None
        }
        
        if progress_callback:
            overall_progress = i / total
            progress_callback(f"Processing {i+1}/{total}: {base_name}", overall_progress)
        
        try:
            remove_silence_from_video(
                video_path,
                output_path,
                silence_thresh=silence_thresh,
                min_silence_len=min_silence_len,
                quality_preset=quality_preset
            )
            result['status'] = 'success'
        except Exception as e:
            result['status'] = 'error'
            result['error'] = str(e)
        
        results.append(result)
    
    if progress_callback:
        progress_callback("Batch processing complete!", 1.0)
    
    return results