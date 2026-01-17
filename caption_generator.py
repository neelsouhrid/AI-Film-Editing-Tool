"""
Caption Generator Module
========================
Generates captions/subtitles from video using OpenAI Whisper.
Outputs SRT files for DaVinci Resolve import and JSON for debugging.
"""

import whisper
import os
import json
import tempfile
from typing import List, Dict, Optional, Callable, Any
from dataclasses import dataclass


@dataclass
class CaptionConfig:
    """Configuration for caption generation."""
    model_size: str = "base"  # tiny, base, small, medium, large
    language: Optional[str] = None  # Auto-detect if None
    word_timestamps: bool = True
    task: str = "transcribe"  # transcribe or translate


# Cache for Whisper models
_model_cache: Dict[str, Any] = {}


def get_whisper_model(model_size: str = "base"):
    """
    Get or load Whisper model with caching.
    
    Args:
        model_size: Model size (tiny, base, small, medium, large)
    
    Returns:
        Loaded Whisper model
    """
    global _model_cache
    
    if model_size not in _model_cache:
        print(f"Loading Whisper model: {model_size}...")
        _model_cache[model_size] = whisper.load_model(model_size)
    
    return _model_cache[model_size]


def transcribe_video(
    video_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
    word_timestamps: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> List[Dict]:
    """
    Transcribe video/audio using Whisper with word-level timestamps.
    
    Args:
        video_path: Path to video or audio file
        model_size: Whisper model size (tiny, base, small, medium, large)
        language: Language code (e.g., 'en', 'es') or None for auto-detect
        word_timestamps: Whether to include word-level timestamps
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        List of segments: [{'start': float, 'end': float, 'text': str, 'words': [...]}]
    
    Raises:
        FileNotFoundError: If video file doesn't exist
        RuntimeError: If transcription fails
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    if progress_callback:
        progress_callback(f"Loading Whisper model ({model_size})...", 0.1)
    
    try:
        model = get_whisper_model(model_size)
        
        if progress_callback:
            progress_callback("Transcribing audio...", 0.2)
        
        # Transcribe with word-level timestamps
        result = model.transcribe(
            video_path,
            word_timestamps=word_timestamps,
            language=language,
            verbose=False
        )
        
        if progress_callback:
            progress_callback("Processing segments...", 0.8)
        
        segments = []
        for seg in result.get('segments', []):
            segment_data = {
                'start': seg['start'],
                'end': seg['end'],
                'text': seg['text'].strip()
            }
            
            # Include word-level data if available
            if word_timestamps and 'words' in seg:
                segment_data['words'] = [
                    {
                        'word': w.get('word', ''),
                        'start': w.get('start', 0),
                        'end': w.get('end', 0)
                    }
                    for w in seg.get('words', [])
                ]
            
            segments.append(segment_data)
        
        if progress_callback:
            progress_callback(f"Transcribed {len(segments)} segments", 1.0)
        
        return segments
        
    except Exception as e:
        raise RuntimeError(f"Transcription failed: {e}")


def format_srt_time(seconds: float) -> str:
    """
    Convert seconds to SRT time format: HH:MM:SS,mmm
    
    Args:
        seconds: Time in seconds (float)
    
    Returns:
        Formatted time string "HH:MM:SS,mmm"
    """
    if seconds < 0:
        seconds = 0
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    
    # Handle rounding overflow
    if millis >= 1000:
        millis = 999
    
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_davinci_srt(
    video_path: str,
    output_srt_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> str:
    """
    Generate SRT subtitle file for DaVinci Resolve import.
    
    SRT is the preferred format for DaVinci Resolve as it's easy to import
    and allows full customization of caption styling within DaVinci.
    
    Args:
        video_path: Path to video file
        output_srt_path: Path for output SRT file
        model_size: Whisper model size
        language: Language code or None for auto-detect
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        Path to generated SRT file
    """
    def internal_callback(status: str, progress: float):
        if progress_callback:
            # Scale progress to 0-0.9 for transcription
            progress_callback(status, progress * 0.9)
    
    segments = transcribe_video(
        video_path,
        model_size=model_size,
        language=language,
        word_timestamps=False,
        progress_callback=internal_callback
    )
    
    if progress_callback:
        progress_callback("Writing SRT file...", 0.95)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_srt_path) if os.path.dirname(output_srt_path) else '.', exist_ok=True)
    
    with open(output_srt_path, 'w', encoding='utf-8') as f:
        for i, segment in enumerate(segments, 1):
            start_time = format_srt_time(segment['start'])
            end_time = format_srt_time(segment['end'])
            text = segment['text'].strip()
            
            # Skip empty segments
            if not text:
                continue
            
            # SRT format:
            # 1
            # 00:00:00,000 --> 00:00:02,300
            # Hello world
            
            f.write(f"{i}\n")
            f.write(f"{start_time} --> {end_time}\n")
            f.write(f"{text}\n\n")
    
    if progress_callback:
        progress_callback("SRT file complete!", 1.0)
    
    print(f"✅ SRT file saved: {output_srt_path}")
    return output_srt_path


def generate_json_transcript(
    video_path: str,
    output_json_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
    include_word_level: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> str:
    """
    Generate JSON transcript with full caption data.
    Useful for debugging or custom processing.
    
    Args:
        video_path: Path to video file
        output_json_path: Path for output JSON file
        model_size: Whisper model size
        language: Language code or None for auto-detect
        include_word_level: Whether to include word-level timestamps
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        Path to generated JSON file
    """
    def internal_callback(status: str, progress: float):
        if progress_callback:
            progress_callback(status, progress * 0.9)
    
    segments = transcribe_video(
        video_path,
        model_size=model_size,
        language=language,
        word_timestamps=include_word_level,
        progress_callback=internal_callback
    )
    
    if progress_callback:
        progress_callback("Building JSON structure...", 0.92)
    
    # Build JSON data structure
    data = {
        'video': os.path.basename(video_path),
        'video_path': os.path.abspath(video_path),
        'model_size': model_size,
        'language': language or 'auto',
        'total_segments': len(segments),
        'captions': []
    }
    
    total_duration = 0
    total_words = 0
    
    for segment in segments:
        caption_data = {
            'start': segment['start'],
            'end': segment['end'],
            'duration': segment['end'] - segment['start'],
            'text': segment['text']
        }
        
        if include_word_level and 'words' in segment:
            caption_data['words'] = segment['words']
            total_words += len(segment['words'])
        
        data['captions'].append(caption_data)
        total_duration = max(total_duration, segment['end'])
    
    data['total_duration'] = total_duration
    data['total_words'] = total_words
    
    if progress_callback:
        progress_callback("Writing JSON file...", 0.95)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_json_path) if os.path.dirname(output_json_path) else '.', exist_ok=True)
    
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    if progress_callback:
        progress_callback("JSON transcript complete!", 1.0)
    
    print(f"✅ JSON transcript saved: {output_json_path}")
    return output_json_path


def timecode_from_seconds(seconds: float, fps: int = 30) -> str:
    """
    Convert seconds to DaVinci timecode format: HH:MM:SS:FF
    
    Args:
        seconds: Time in seconds
        fps: Frames per second (default: 30)
    
    Returns:
        Formatted timecode string "HH:MM:SS:FF"
    """
    if seconds < 0:
        seconds = 0
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    frames = int((seconds - int(seconds)) * fps)
    
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"


def batch_generate_captions(
    video_paths: List[str],
    output_dir: str,
    model_size: str = "base",
    language: Optional[str] = None,
    generate_json: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> List[Dict[str, str]]:
    """
    Generate captions for multiple videos.
    
    Args:
        video_paths: List of video file paths
        output_dir: Directory for output files
        model_size: Whisper model size
        language: Language code or None for auto-detect
        generate_json: Whether to also generate JSON transcripts
        progress_callback: Optional callback function(status, progress)
    
    Returns:
        List of dicts with keys: 'video', 'srt', 'json', 'status', 'error'
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []
    total = len(video_paths)
    
    # Pre-load model to avoid multiple loads
    if progress_callback:
        progress_callback(f"Loading Whisper model ({model_size})...", 0.0)
    get_whisper_model(model_size)
    
    for i, video_path in enumerate(video_paths):
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        srt_path = os.path.join(output_dir, f"{base_name}_captions.srt")
        json_path = os.path.join(output_dir, f"{base_name}_transcript.json")
        
        result = {
            'video': video_path,
            'srt': srt_path,
            'json': json_path if generate_json else None,
            'status': 'pending',
            'error': None
        }
        
        if progress_callback:
            base_progress = i / total
            progress_callback(f"Processing {i+1}/{total}: {base_name}", base_progress)
        
        try:
            # Generate SRT
            generate_davinci_srt(
                video_path,
                srt_path,
                model_size=model_size,
                language=language
            )
            
            # Generate JSON if requested
            if generate_json:
                generate_json_transcript(
                    video_path,
                    json_path,
                    model_size=model_size,
                    language=language,
                    include_word_level=True
                )
            
            result['status'] = 'success'
            
        except Exception as e:
            result['status'] = 'error'
            result['error'] = str(e)
        
        results.append(result)
    
    if progress_callback:
        successful = sum(1 for r in results if r['status'] == 'success')
        progress_callback(f"Completed {successful}/{total} videos", 1.0)
    
    return results


def get_caption_segments_for_xml(
    video_path: str,
    model_size: str = "base",
    language: Optional[str] = None
) -> List[Dict]:
    """
    Get caption segments formatted for XML generation.
    
    Args:
        video_path: Path to video file
        model_size: Whisper model size
        language: Language code or None
    
    Returns:
        List of caption segments: [{'start': float, 'end': float, 'text': str}]
    """
    segments = transcribe_video(
        video_path,
        model_size=model_size,
        language=language,
        word_timestamps=False
    )
    
    return [
        {
            'start': seg['start'],
            'end': seg['end'],
            'text': seg['text'].strip()
        }
        for seg in segments
        if seg['text'].strip()  # Filter out empty segments
    ]


# Legacy compatibility
def generate_davinci_subtitle_xml(video_path: str, output_xml_path: str, fps: int = 30) -> str:
    """
    Generate DaVinci Resolve compatible subtitle XML (FCPXML format).
    
    DEPRECATED: Use generate_davinci_srt() instead for simpler DaVinci import,
    or use xml_generator.generate_davinci_compound_xml() for full timeline + captions.
    """
    import xml.etree.ElementTree as ET
    from xml.dom import minidom
    
    segments = transcribe_video(video_path)
    
    # Create FCPXML structure
    root = ET.Element("fcpxml", version="1.9")
    
    # Resources
    resources = ET.SubElement(root, "resources")
    
    # Format
    format_elem = ET.SubElement(resources, "format",
                                id="r1",
                                name="FFVideoFormat1080p30",
                                frameDuration="1001/30000s",
                                width="1920",
                                height="1080")
    
    # Asset
    asset = ET.SubElement(resources, "asset",
                         id="r2",
                         name=os.path.basename(video_path),
                         src=f"file://{os.path.abspath(video_path)}",
                         hasVideo="1",
                         hasAudio="1")
    
    # Library structure
    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="AI Captions")
    project = ET.SubElement(event, "project", name=os.path.basename(video_path))
    
    sequence = ET.SubElement(project, "sequence",
                            format="r1",
                            tcStart="0s",
                            tcFormat="NDF",
                            audioLayout="stereo",
                            audioRate="48k")
    
    spine = ET.SubElement(sequence, "spine")
    
    # Video clip
    video_clip = ET.SubElement(spine, "asset-clip",
                              ref="r2",
                              offset="0s",
                              name=os.path.basename(video_path),
                              format="r1",
                              tcFormat="NDF")
    
    # Captions
    for i, segment in enumerate(segments):
        start_time = f"{segment['start']}s"
        duration = f"{segment['end'] - segment['start']}s"
        
        caption = ET.SubElement(spine, "caption",
                               offset=start_time,
                               duration=duration,
                               name=f"Caption {i+1}")
        
        text_elem = ET.SubElement(caption, "text")
        text_style = ET.SubElement(text_elem, "text-style", ref="ts1")
        text_style.text = segment['text'].strip()
    
    # Pretty print
    xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    
    with open(output_xml_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)
    
    print(f"✅ Subtitle XML saved: {output_xml_path}")
    return output_xml_path