"""
Film Module
===========
Core video editing functions using MoviePy.
Provides basic video manipulation utilities.
"""

from moviepy.editor import (
    VideoFileClip, 
    TextClip, 
    CompositeVideoClip,
    concatenate_videoclips,
    vfx
)
import os
from typing import Optional, Tuple


def convert_to_grayscale(input_path: str, output_path: str) -> str:
    """
    Convert video to black and white.
    
    Args:
        input_path: Path to input video
        output_path: Path for output video
    
    Returns:
        Path to output video
    """
    video = VideoFileClip(input_path)
    bw_video = video.fx(vfx.blackwhite)
    bw_video.write_videofile(output_path, codec='libx264', audio_codec='aac')
    video.close()
    bw_video.close()
    return output_path


def adjust_speed(input_path: str, output_path: str, speed_factor: float) -> str:
    """
    Speed up or slow down video.
    
    Args:
        input_path: Path to input video
        output_path: Path for output video
        speed_factor: Speed multiplier (2.0 = 2x faster, 0.5 = 2x slower)
    
    Returns:
        Path to output video
    """
    video = VideoFileClip(input_path)
    speed_video = video.fx(vfx.speedx, speed_factor)
    speed_video.write_videofile(output_path, codec='libx264', audio_codec='aac')
    video.close()
    speed_video.close()
    return output_path


def add_text_overlay(
    input_path: str, 
    output_path: str, 
    text: str, 
    duration: Optional[float] = None,
    position: str = "bottom",
    fontsize: int = 48,
    color: str = "white"
) -> str:
    """
    Add text overlay to video.
    
    Args:
        input_path: Path to input video
        output_path: Path for output video
        text: Text to display
        duration: Duration of text display (None = full video)
        position: Position ('top', 'center', 'bottom')
        fontsize: Font size
        color: Text color
    
    Returns:
        Path to output video
    """
    video = VideoFileClip(input_path)
    
    text_duration = duration if duration else video.duration
    
    # Create text clip
    txt_clip = TextClip(
        text,
        fontsize=fontsize,
        color=color,
        font='Arial'
    ).set_position(position).set_duration(text_duration)
    
    # Composite video with text
    result = CompositeVideoClip([video, txt_clip])
    result.write_videofile(output_path, codec='libx264', audio_codec='aac')
    
    video.close()
    result.close()
    
    return output_path


def remove_audio_noise(input_path: str, output_path: str) -> str:
    """
    Basic audio cleaning using high-pass filter.
    Note: For better results, use dedicated audio processing tools.
    
    Args:
        input_path: Path to input video
        output_path: Path for output video
    
    Returns:
        Path to output video
    """
    from pydub import AudioSegment
    from pydub.effects import high_pass_filter, low_pass_filter
    import tempfile
    
    video = VideoFileClip(input_path)
    
    if video.audio is None:
        video.write_videofile(output_path, codec='libx264')
        video.close()
        return output_path
    
    # Extract audio
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
        temp_audio_path = temp_audio.name
    
    video.audio.write_audiofile(temp_audio_path, verbose=False, logger=None)
    
    # Process audio
    audio = AudioSegment.from_file(temp_audio_path)
    
    # Apply high-pass filter to remove low rumble (below 80Hz)
    cleaned = high_pass_filter(audio, 80)
    
    # Apply low-pass filter to remove high-frequency noise (above 15kHz)
    cleaned = low_pass_filter(cleaned, 15000)
    
    # Normalize
    cleaned = cleaned.normalize()
    
    # Save processed audio
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_clean:
        temp_clean_path = temp_clean.name
    
    cleaned.export(temp_clean_path, format='wav')
    
    # Merge with video
    from moviepy.editor import AudioFileClip
    new_audio = AudioFileClip(temp_clean_path)
    final = video.set_audio(new_audio)
    final.write_videofile(output_path, codec='libx264', audio_codec='aac')
    
    # Cleanup
    video.close()
    new_audio.close()
    final.close()
    os.unlink(temp_audio_path)
    os.unlink(temp_clean_path)
    
    return output_path


def trim_video(
    input_path: str, 
    output_path: str, 
    start_time: float, 
    end_time: float
) -> str:
    """
    Trim video to specified time range.
    
    Args:
        input_path: Path to input video
        output_path: Path for output video
        start_time: Start time in seconds
        end_time: End time in seconds
    
    Returns:
        Path to output video
    """
    video = VideoFileClip(input_path)
    trimmed = video.subclip(start_time, end_time)
    trimmed.write_videofile(output_path, codec='libx264', audio_codec='aac')
    video.close()
    trimmed.close()
    return output_path


def concatenate_videos(input_paths: list, output_path: str) -> str:
    """
    Concatenate multiple videos into one.
    
    Args:
        input_paths: List of paths to input videos
        output_path: Path for output video
    
    Returns:
        Path to output video
    """
    clips = [VideoFileClip(p) for p in input_paths]
    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(output_path, codec='libx264', audio_codec='aac')
    
    for clip in clips:
        clip.close()
    final.close()
    
    return output_path


def get_video_info(video_path: str) -> dict:
    """
    Get video metadata.
    
    Args:
        video_path: Path to video file
    
    Returns:
        Dictionary with video info
    """
    video = VideoFileClip(video_path)
    
    info = {
        'duration': video.duration,
        'size': video.size,
        'fps': video.fps,
        'has_audio': video.audio is not None
    }
    
    video.close()
    return info