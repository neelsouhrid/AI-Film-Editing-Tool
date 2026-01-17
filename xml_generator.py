"""
XML Generator Module
====================
Generates DaVinci Resolve compatible FCPXML files for timeline import.
Supports video clips with embedded caption data and SRT references.
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import os
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ProjectSettings:
    """Settings for the generated project."""
    name: str = "AI Edited Project"
    fps: int = 30
    width: int = 1920
    height: int = 1080
    audio_rate: str = "48000"
    audio_layout: str = "stereo"


def seconds_to_fcpxml_time(seconds: float, fps: int = 30) -> str:
    """
    Convert seconds to FCPXML time format.
    FCPXML uses rational time like "1001/30000s" for frame-accurate timing.
    
    Args:
        seconds: Time in seconds
        fps: Frames per second
    
    Returns:
        FCPXML time string
    """
    # For simplicity, use decimal seconds format which FCPXML also supports
    return f"{seconds:.6f}s"


def frame_duration_for_fps(fps: int) -> str:
    """
    Get frame duration string for FCPXML format element.
    
    Args:
        fps: Frames per second
    
    Returns:
        Frame duration string (e.g., "1001/30000s" for 29.97fps)
    """
    # Common frame rates and their frame durations
    frame_durations = {
        24: "1001/24000s",      # 23.976
        25: "1/25s",            # 25 PAL
        30: "1001/30000s",      # 29.97 NTSC
        50: "1/50s",            # 50
        60: "1001/60000s",      # 59.94
    }
    
    return frame_durations.get(fps, f"1/{fps}s")


def get_video_duration(video_path: str) -> float:
    """
    Get video duration in seconds.
    
    Args:
        video_path: Path to video file
    
    Returns:
        Duration in seconds
    """
    try:
        from moviepy.editor import VideoFileClip
        video = VideoFileClip(video_path)
        duration = video.duration
        video.close()
        return duration
    except Exception as e:
        print(f"Error getting video duration: {e}")
        return 0.0


def generate_davinci_timeline_xml(
    clips_info: List[Dict],
    output_path: str = "timeline.xml",
    fps: int = 30,
    project_name: str = "AI Generated Timeline"
) -> str:
    """
    Generate DaVinci Resolve compatible timeline XML (FCPXML format).
    
    Args:
        clips_info: List of dicts with:
            - 'path': video file path
            - 'start': start time in video (seconds), optional
            - 'end': end time in video (seconds), optional
            - 'captions_srt': optional path to SRT file
        output_path: Path for output XML file
        fps: Frames per second
        project_name: Name for the project
    
    Returns:
        Path to generated XML file
    """
    # Create FCPXML root
    root = ET.Element("fcpxml", version="1.9")
    
    # Resources section
    resources = ET.SubElement(root, "resources")
    
    # Format definition
    format_id = "r1"
    format_name = f"FFVideoFormat{1080}p{fps}"
    
    ET.SubElement(resources, "format",
                  id=format_id,
                  name=format_name,
                  frameDuration=frame_duration_for_fps(fps),
                  width="1920",
                  height="1080")
    
    # Add each video as an asset
    asset_ids = {}
    for i, clip in enumerate(clips_info):
        asset_id = f"r{i+2}"
        asset_ids[clip['path']] = asset_id
        
        video_path = clip['path']
        duration = get_video_duration(video_path)
        
        ET.SubElement(resources, "asset",
                     id=asset_id,
                     name=os.path.basename(video_path),
                     src=f"file://{os.path.abspath(video_path)}",
                     hasVideo="1",
                     hasAudio="1",
                     duration=seconds_to_fcpxml_time(duration, fps))
    
    # Library structure
    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="AI Edited Timeline")
    project = ET.SubElement(event, "project", name=project_name)
    
    # Calculate total duration
    total_duration = 0.0
    for clip in clips_info:
        clip_start = clip.get('start', 0)
        clip_end = clip.get('end', get_video_duration(clip['path']))
        total_duration += (clip_end - clip_start)
    
    # Sequence
    sequence = ET.SubElement(project, "sequence",
                            format=format_id,
                            tcStart="0s",
                            tcFormat="NDF",
                            duration=seconds_to_fcpxml_time(total_duration, fps),
                            audioLayout="stereo",
                            audioRate="48k")
    
    spine = ET.SubElement(sequence, "spine")
    
    # Add clips to timeline
    current_offset = 0.0
    
    for clip in clips_info:
        video_path = clip['path']
        clip_start = clip.get('start', 0)
        clip_end = clip.get('end', get_video_duration(video_path))
        clip_duration = clip_end - clip_start
        
        asset_id = asset_ids[video_path]
        
        # Create asset-clip element
        clip_elem = ET.SubElement(spine, "asset-clip",
                                 ref=asset_id,
                                 offset=seconds_to_fcpxml_time(current_offset, fps),
                                 name=os.path.basename(video_path),
                                 duration=seconds_to_fcpxml_time(clip_duration, fps),
                                 start=seconds_to_fcpxml_time(clip_start, fps),
                                 format=format_id,
                                 tcFormat="NDF")
        
        # Add SRT reference as note if provided
        if 'captions_srt' in clip and clip['captions_srt']:
            note_elem = ET.SubElement(clip_elem, "note")
            note_elem.text = f"Captions: {os.path.basename(clip['captions_srt'])}"
        
        current_offset += clip_duration
    
    # Pretty print and save
    xml_str = prettify_xml(root)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)
    
    print(f"✅ Timeline XML saved: {output_path}")
    return output_path


def generate_davinci_compound_xml(
    clips_info_with_captions: List[Dict],
    output_path: str = "compound_timeline.xml",
    fps: int = 30,
    project_name: str = "AI Edited Project with Captions"
) -> str:
    """
    Generate XML that includes BOTH video timeline AND caption data.
    This is the COMPLETE package for DaVinci import.
    
    Args:
        clips_info_with_captions: List of dicts with:
            - 'video_path': path to video file
            - 'start': start time in source video (seconds)
            - 'end': end time in source video (seconds)
            - 'caption_segments': list of {'start', 'end', 'text'} dicts
            - 'srt_file': optional path to SRT file
        output_path: Path for output XML file
        fps: Frames per second
        project_name: Name for the project
    
    Returns:
        Path to generated XML file
    """
    # Create FCPXML root
    root = ET.Element("fcpxml", version="1.9")
    
    # Resources section
    resources = ET.SubElement(root, "resources")
    
    # Format definition
    format_id = "r1"
    ET.SubElement(resources, "format",
                  id=format_id,
                  name=f"FFVideoFormat1080p{fps}",
                  frameDuration=frame_duration_for_fps(fps),
                  width="1920",
                  height="1080")
    
    # Add video assets
    asset_ids = {}
    for i, clip in enumerate(clips_info_with_captions):
        video_path = clip['video_path']
        asset_id = f"r{i+10}"  # Start at r10 to avoid conflict with format/style IDs
        asset_ids[video_path] = asset_id
        
        duration = clip.get('end', get_video_duration(video_path)) - clip.get('start', 0)
        
        ET.SubElement(resources, "asset",
                     id=asset_id,
                     name=os.path.basename(video_path),
                     src=f"file://{os.path.abspath(video_path)}",
                     hasVideo="1",
                     hasAudio="1")
    
    # Library structure
    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="AI Edited Project")
    project = ET.SubElement(event, "project", name=project_name)
    
    # Calculate total duration
    total_duration = 0.0
    for clip in clips_info_with_captions:
        clip_duration = clip.get('end', 0) - clip.get('start', 0)
        if clip_duration <= 0:
            clip_duration = get_video_duration(clip['video_path'])
        total_duration += clip_duration
    
    # Sequence
    sequence = ET.SubElement(project, "sequence",
                            format=format_id,
                            tcStart="0s",
                            tcFormat="NDF",
                            duration=seconds_to_fcpxml_time(total_duration, fps),
                            audioLayout="stereo",
                            audioRate="48k")
    
    spine = ET.SubElement(sequence, "spine")
    
    # Build timeline with clips and captions
    timeline_offset = 0.0
    
    for clip in clips_info_with_captions:
        video_path = clip['video_path']
        clip_start = clip.get('start', 0)
        clip_end = clip.get('end', get_video_duration(video_path))
        clip_duration = clip_end - clip_start
        
        if clip_duration <= 0:
            continue
        
        asset_id = asset_ids[video_path]
        
        # Create asset-clip element
        clip_elem = ET.SubElement(spine, "asset-clip",
                                 ref=asset_id,
                                 offset=seconds_to_fcpxml_time(timeline_offset, fps),
                                 name=os.path.basename(video_path),
                                 duration=seconds_to_fcpxml_time(clip_duration, fps),
                                 start=seconds_to_fcpxml_time(clip_start, fps),
                                 format=format_id)
        
        # NOTE: We removed inline <title> elements because they cause
        # "title effect not found" errors in DaVinci Resolve.
        # Instead, captions should be imported separately using SRT files:
        # Right-click timeline → Subtitles → Import Subtitle
        
        # Add note with SRT file reference for manual import
        if 'srt_file' in clip and clip['srt_file']:
            note_elem = ET.SubElement(clip_elem, "note")
            note_elem.text = f"Import subtitles from: {os.path.basename(clip['srt_file'])}"
        elif 'caption_segments' in clip and clip['caption_segments']:
            # If we have captions but no SRT file, add a reminder
            note_elem = ET.SubElement(clip_elem, "note")
            note_elem.text = f"This clip has {len(clip['caption_segments'])} caption segments. Import SRT file separately."
        
        timeline_offset += clip_duration
    
    # Pretty print and save
    xml_str = prettify_xml(root)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)
    
    print(f"✅ Compound XML saved: {output_path}")
    return output_path


def generate_simple_srt_import_xml(
    video_path: str,
    srt_path: str,
    output_path: str = "srt_project.xml",
    fps: int = 30
) -> str:
    """
    Generate minimal XML for importing a video with separate SRT file.
    DaVinci will import the video, and you manually import the SRT.
    
    Args:
        video_path: Path to video file
        srt_path: Path to SRT subtitle file
        output_path: Path for output XML
        fps: Frames per second
    
    Returns:
        Path to generated XML file
    """
    clips_info = [{
        'path': video_path,
        'captions_srt': srt_path
    }]
    
    return generate_davinci_timeline_xml(
        clips_info,
        output_path=output_path,
        fps=fps,
        project_name=f"Project - {os.path.basename(video_path)}"
    )


def generate_xmeml_v5(
    clips_info: List[Dict],
    output_path: str = "timeline_xmeml.xml",
    fps: int = 30,
    project_name: str = "AI Generated Timeline"
) -> str:
    """
    Generate XMEML v5 format (older format, better compatibility with some systems).
    
    Note: FCPXML (v1.9) is preferred for DaVinci Resolve 17+.
    Use this for older systems or Premiere Pro compatibility.
    
    Args:
        clips_info: List of clip dictionaries
        output_path: Path for output XML
        fps: Frames per second
        project_name: Project name
    
    Returns:
        Path to generated XML file
    """
    # Create XMEML root
    root = ET.Element("xmeml", version="5")
    
    # Sequence
    sequence = ET.SubElement(root, "sequence")
    
    # Sequence metadata
    name_elem = ET.SubElement(sequence, "name")
    name_elem.text = project_name
    
    # Duration (in frames)
    total_duration = 0.0
    for clip in clips_info:
        clip_start = clip.get('start', 0)
        clip_end = clip.get('end', get_video_duration(clip['path']))
        total_duration += (clip_end - clip_start)
    
    duration_elem = ET.SubElement(sequence, "duration")
    duration_elem.text = str(int(total_duration * fps))
    
    # Rate
    rate = ET.SubElement(sequence, "rate")
    timebase = ET.SubElement(rate, "timebase")
    timebase.text = str(fps)
    ntsc = ET.SubElement(rate, "ntsc")
    ntsc.text = "TRUE" if fps in [24, 30, 60] else "FALSE"
    
    # Media
    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    track = ET.SubElement(video, "track")
    
    # Add clips
    current_start = 0
    
    for clip in clips_info:
        video_path = clip['path']
        clip_start = clip.get('start', 0)
        clip_end = clip.get('end', get_video_duration(video_path))
        clip_duration = clip_end - clip_start
        
        clipitem = ET.SubElement(track, "clipitem")
        
        # Clip name
        clip_name = ET.SubElement(clipitem, "name")
        clip_name.text = os.path.basename(video_path)
        
        # Duration
        clip_dur = ET.SubElement(clipitem, "duration")
        clip_dur.text = str(int(clip_duration * fps))
        
        # Start/End in timeline
        start_elem = ET.SubElement(clipitem, "start")
        start_elem.text = str(int(current_start * fps))
        
        end_elem = ET.SubElement(clipitem, "end")
        end_elem.text = str(int((current_start + clip_duration) * fps))
        
        # In/Out points in source
        in_elem = ET.SubElement(clipitem, "in")
        in_elem.text = str(int(clip_start * fps))
        
        out_elem = ET.SubElement(clipitem, "out")
        out_elem.text = str(int(clip_end * fps))
        
        # File reference
        file_elem = ET.SubElement(clipitem, "file")
        pathurl = ET.SubElement(file_elem, "pathurl")
        pathurl.text = f"file://{os.path.abspath(video_path)}"
        
        current_start += clip_duration
    
    # Pretty print and save
    xml_str = prettify_xml(root)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)
    
    print(f"✅ XMEML v5 XML saved: {output_path}")
    return output_path


def prettify_xml(elem: ET.Element) -> str:
    """
    Return a pretty-printed XML string.
    
    Args:
        elem: XML Element
    
    Returns:
        Formatted XML string
    """
    rough_string = ET.tostring(elem, encoding='unicode')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")


def validate_fcpxml_structure(xml_path: str) -> Tuple[bool, List[str]]:
    """
    Basic validation of FCPXML structure.
    
    Args:
        xml_path: Path to XML file
    
    Returns:
        Tuple of (is_valid, list_of_issues)
    """
    issues = []
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Check root element
        if root.tag != "fcpxml":
            issues.append(f"Root element should be 'fcpxml', found '{root.tag}'")
        
        # Check version
        version = root.get('version')
        if not version:
            issues.append("Missing 'version' attribute on fcpxml element")
        
        # Check for resources
        resources = root.find('resources')
        if resources is None:
            issues.append("Missing 'resources' element")
        else:
            # Check for format
            format_elem = resources.find('format')
            if format_elem is None:
                issues.append("Missing 'format' element in resources")
        
        # Check for library structure
        library = root.find('library')
        if library is None:
            issues.append("Missing 'library' element")
        else:
            event = library.find('event')
            if event is None:
                issues.append("Missing 'event' element in library")
            else:
                project = event.find('project')
                if project is None:
                    issues.append("Missing 'project' element in event")
        
    except ET.ParseError as e:
        issues.append(f"XML parse error: {e}")
    except FileNotFoundError:
        issues.append(f"File not found: {xml_path}")
    
    return len(issues) == 0, issues


def get_xml_summary(xml_path: str) -> str:
    """
    Generate a text summary of an FCPXML file.
    
    Args:
        xml_path: Path to XML file
    
    Returns:
        Summary string
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        lines = ["📄 FCPXML SUMMARY", "=" * 40, ""]
        
        # Version
        version = root.get('version', 'unknown')
        lines.append(f"Version: {version}")
        
        # Resources
        resources = root.find('resources')
        if resources is not None:
            asset_count = len(resources.findall('asset'))
            lines.append(f"Assets: {asset_count}")
        
        # Library/Project info
        library = root.find('library')
        if library is not None:
            event = library.find('event')
            if event is not None:
                lines.append(f"Event: {event.get('name', 'unnamed')}")
                project = event.find('project')
                if project is not None:
                    lines.append(f"Project: {project.get('name', 'unnamed')}")
        
        # Count clips in spine
        spine = root.find('.//spine')
        if spine is not None:
            clip_count = len(spine.findall('asset-clip'))
            title_count = len(spine.findall('.//title'))
            lines.append(f"Clips in timeline: {clip_count}")
            lines.append(f"Caption/Title elements: {title_count}")
        
        lines.append("")
        lines.append(f"File: {xml_path}")
        
        return "\n".join(lines)
        
    except Exception as e:
        return f"Error reading XML: {e}"