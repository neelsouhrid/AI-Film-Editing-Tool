"""
AI Film Editor Pro - Gradio Interface
======================================
Professional Gradio GUI for AI-powered film editing with:
- Best clip selection using AI analysis
- Silence removal from videos
- Auto-caption generation with Whisper
- DaVinci Resolve XML export
"""

import gradio as gr
import os
import shutil
import zipfile
import tempfile
from typing import List, Tuple, Optional, Any
from pathlib import Path

# Import our modules
from clip_selector import select_best_clips, get_clip_analysis_summary, ScoringWeights
from caption_generator import (
    generate_davinci_srt, 
    generate_json_transcript, 
    transcribe_video,
    batch_generate_captions,
    get_caption_segments_for_xml
)
from audio_processor import (
    remove_silence_from_video, 
    batch_remove_silence,
    detect_speech_segments
)
from xml_generator import (
    generate_davinci_timeline_xml, 
    generate_davinci_compound_xml,
    get_xml_summary
)


# Output directory
OUTPUT_DIR = "outputs"
VIDEOS_DIR = os.path.join(OUTPUT_DIR, "processed_videos")
CAPTIONS_DIR = os.path.join(OUTPUT_DIR, "captions")
XML_DIR = os.path.join(OUTPUT_DIR, "xml_files")


def ensure_output_dirs():
    """Create output directories if they don't exist."""
    for dir_path in [OUTPUT_DIR, VIDEOS_DIR, CAPTIONS_DIR, XML_DIR]:
        os.makedirs(dir_path, exist_ok=True)


def cleanup_temp_files():
    """Clean up temporary files from previous runs."""
    try:
        for dir_path in [VIDEOS_DIR, CAPTIONS_DIR, XML_DIR]:
            if os.path.exists(dir_path):
                for f in os.listdir(dir_path):
                    file_path = os.path.join(dir_path, f)
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
    except Exception as e:
        print(f"Cleanup warning: {e}")


def process_select_best_clips(
    files: List[Any],
    top_n: int,
    weight_visual: float,
    weight_audio: float,
    weight_content: float,
    weight_motion: float,
    progress: gr.Progress = gr.Progress()
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Analyze and rank videos by quality.
    """
    if not files:
        return "❌ Please upload videos first!", None, None
    
    ensure_output_dirs()
    video_paths = [file.name for file in files]
    
    progress(0, desc="Starting clip analysis...")
    
    # Create custom weights
    weights = ScoringWeights(
        visual=weight_visual,
        audio=weight_audio,
        content=weight_content,
        motion=weight_motion
    )
    
    # Normalize weights
    total = weights.visual + weights.audio + weights.content + weights.motion
    if total > 0:
        weights.visual /= total
        weights.audio /= total
        weights.content /= total
        weights.motion /= total
    
    def update_progress(status: str, prog: float):
        progress(prog, desc=status)
    
    # Select best clips
    best_clips = select_best_clips(
        video_paths,
        top_n=top_n,
        weights=weights,
        progress_callback=update_progress
    )
    
    # Generate summary
    summary = get_clip_analysis_summary(best_clips)
    
    # Create results JSON for download
    import json
    results_path = os.path.join(OUTPUT_DIR, "clip_analysis_results.json")
    with open(results_path, 'w') as f:
        json.dump([{
            'rank': c['rank'],
            'path': os.path.basename(c['path']),
            'score': round(c['score'], 2),
            'breakdown': {k: round(v, 2) for k, v in c['breakdown'].items()}
        } for c in best_clips], f, indent=2)
    
    result_text = "🏆 CLIP ANALYSIS COMPLETE!\n\n"
    result_text += f"Analyzed {len(video_paths)} videos\n"
    result_text += f"Selected top {len(best_clips)} clips\n\n"
    result_text += summary
    
    return result_text, results_path, None


def process_remove_silence(
    files: List[Any],
    silence_thresh: int,
    min_silence_len: int,
    top_n: int,
    video_quality: str,
    progress: gr.Progress = gr.Progress()
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Remove silence from videos.
    """
    if not files:
        return "❌ Please upload videos first!", None, None
    
    ensure_output_dirs()
    cleanup_temp_files()
    
    video_paths = [file.name for file in files[:top_n]]  # Limit to top_n
    
    # Convert quality dropdown value to preset name
    quality_map = {
        "Ultra (Lossless)": "ultra",
        "High": "high",
        "Medium": "medium",
        "Low": "low",
        "Tiny": "tiny"
    }
    quality_preset = quality_map.get(video_quality, "medium")
    
    progress(0, desc="Starting silence removal...")
    
    def update_progress(status: str, prog: float):
        progress(prog, desc=status)
    
    # Batch process
    results = batch_remove_silence(
        video_paths,
        VIDEOS_DIR,
        silence_thresh=silence_thresh,
        min_silence_len=min_silence_len,
        quality_preset=quality_preset,
        progress_callback=update_progress
    )
    
    # Create ZIP with trimmed videos
    zip_path = os.path.join(OUTPUT_DIR, "trimmed_videos.zip")
    successful = 0
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for result in results:
            if result['status'] == 'success' and os.path.exists(result['output']):
                zipf.write(result['output'], os.path.basename(result['output']))
                successful += 1
    
    # Build result text
    result_text = "✂️ SILENCE REMOVAL COMPLETE!\n\n"
    result_text += f"Processed: {len(results)} videos\n"
    result_text += f"Successful: {successful}\n"
    result_text += f"Failed: {len(results) - successful}\n\n"
    
    result_text += "📊 DETAILS:\n"
    for r in results:
        status_icon = "✅" if r['status'] == 'success' else "❌"
        result_text += f"{status_icon} {os.path.basename(r['input'])}\n"
        if r['error']:
            result_text += f"   Error: {r['error']}\n"
    
    return result_text, zip_path, None


def process_generate_captions(
    files: List[Any],
    model_size: str,
    language: Optional[str],
    top_n: int,
    progress: gr.Progress = gr.Progress()
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Generate SRT captions for DaVinci Resolve.
    """
    if not files:
        return "❌ Please upload videos first!", None, None
    
    ensure_output_dirs()
    cleanup_temp_files()
    
    video_paths = [file.name for file in files[:top_n]]
    language = language if language and language != "Auto-detect" else None
    
    progress(0, desc="Starting caption generation...")
    
    def update_progress(status: str, prog: float):
        progress(prog, desc=status)
    
    # Batch generate captions
    results = batch_generate_captions(
        video_paths,
        CAPTIONS_DIR,
        model_size=model_size.lower(),
        language=language,
        generate_json=True,
        progress_callback=update_progress
    )
    
    # Create ZIP with all caption files
    zip_path = os.path.join(OUTPUT_DIR, "caption_files.zip")
    successful = 0
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for result in results:
            if result['status'] == 'success':
                successful += 1
                if os.path.exists(result['srt']):
                    zipf.write(result['srt'], os.path.basename(result['srt']))
                if result['json'] and os.path.exists(result['json']):
                    zipf.write(result['json'], os.path.basename(result['json']))
    
    # Build result text
    result_text = "🎙️ CAPTION GENERATION COMPLETE!\n\n"
    result_text += f"Processed: {len(results)} videos\n"
    result_text += f"Successful: {successful}\n"
    result_text += f"Whisper Model: {model_size}\n\n"
    
    result_text += "📖 HOW TO USE IN DAVINCI RESOLVE:\n"
    result_text += "1. Import your video to timeline\n"
    result_text += "2. Right-click timeline → Subtitles → Import Subtitle\n"
    result_text += "3. Select the .srt file\n"
    result_text += "4. Customize font, size, color in DaVinci\n\n"
    
    result_text += "📊 DETAILS:\n"
    for r in results:
        status_icon = "✅" if r['status'] == 'success' else "❌"
        result_text += f"{status_icon} {os.path.basename(r['video'])}\n"
        if r['error']:
            result_text += f"   Error: {r['error']}\n"
    
    return result_text, zip_path, None


def process_generate_xml(
    files: List[Any],
    top_n: int,
    project_name: str,
    progress: gr.Progress = gr.Progress()
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Generate DaVinci Resolve timeline XML.
    """
    if not files:
        return "❌ Please upload videos first!", None, None
    
    ensure_output_dirs()
    
    video_paths = [file.name for file in files[:top_n]]
    
    progress(0.3, desc="Building clips info...")
    
    # Build clips info
    clips_info = []
    for path in video_paths:
        clips_info.append({
            'path': path
        })
    
    progress(0.6, desc="Generating XML...")
    
    # Generate XML
    xml_path = os.path.join(XML_DIR, f"{project_name.replace(' ', '_')}.xml")
    generate_davinci_timeline_xml(
        clips_info,
        output_path=xml_path,
        project_name=project_name
    )
    
    progress(1.0, desc="Complete!")
    
    # Build result text
    result_text = "📝 XML TIMELINE GENERATED!\n\n"
    result_text += get_xml_summary(xml_path)
    result_text += "\n\n📖 IMPORT TO DAVINCI RESOLVE:\n"
    result_text += "File → Import → Timeline\n"
    result_text += "Select the XML file\n"
    
    return result_text, xml_path, xml_path


def process_complete_pipeline(
    files: List[Any],
    top_n: int,
    silence_thresh: int,
    min_silence_len: int,
    model_size: str,
    language: Optional[str],
    weight_visual: float,
    weight_audio: float,
    weight_content: float,
    weight_motion: float,
    video_quality: str,
    multi_clip_mode: str,
    progress: gr.Progress = gr.Progress()
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Complete pipeline: Select → Trim → Caption → XML
    """
    if not files:
        return "❌ Please upload videos first!", None, None
    
    ensure_output_dirs()
    cleanup_temp_files()
    
    video_paths = [file.name for file in files]
    language = language if language and language != "Auto-detect" else None
    
    # Convert quality dropdown value to preset name
    quality_map = {
        "Ultra (Lossless)": "ultra",
        "High": "high",
        "Medium": "medium",
        "Low": "low",
        "Tiny": "tiny"
    }
    quality_preset = quality_map.get(video_quality, "medium")
    
    result_log = "🎬 COMPLETE PIPELINE STARTED\n\n"
    result_log += f"📋 Mode: {multi_clip_mode}\n"
    result_log += f"🎬 Quality: {video_quality}\n\n"
    
    # =====================
    # STEP 1: Select Best Clips
    # =====================
    progress(0.05, desc="Step 1/4: Analyzing clips...")
    result_log += "📊 STEP 1/4: Selecting Best Clips\n"
    
    weights = ScoringWeights(
        visual=weight_visual,
        audio=weight_audio,
        content=weight_content,
        motion=weight_motion
    )
    
    # Normalize
    total = weights.visual + weights.audio + weights.content + weights.motion
    if total > 0:
        weights.visual /= total
        weights.audio /= total
        weights.content /= total
        weights.motion /= total
    
    try:
        best_clips = select_best_clips(
            video_paths,
            top_n=top_n,
            weights=weights
        )
        result_log += f"  ✅ Selected {len(best_clips)} clips\n\n"
    except Exception as e:
        result_log += f"  ⚠️ Selection error: {e}, using all clips\n\n"
        best_clips = [{'path': p, 'score': 0, 'breakdown': {}} for p in video_paths[:top_n]]
    
    # Handle multi-clip mode
    if multi_clip_mode == "Best Clip Only" and len(best_clips) > 1:
        result_log += f"  📌 Best Clip Only mode: Using only #{1} ranked clip\n\n"
        best_clips = [best_clips[0]]
    
    # =====================
    # STEP 2: Remove Silence
    # =====================
    progress(0.25, desc="Step 2/4: Removing silence...")
    result_log += "✂️ STEP 2/4: Removing Silence\n"
    
    trimmed_clips = []
    for i, clip in enumerate(best_clips):
        progress(0.25 + (0.25 * i / len(best_clips)), desc=f"Trimming clip {i+1}/{len(best_clips)}")
        
        base_name = os.path.basename(clip['path'])
        name, ext = os.path.splitext(base_name)
        trimmed_path = os.path.join(VIDEOS_DIR, f"trimmed_{i+1}_{name}{ext}")
        
        try:
            remove_silence_from_video(
                clip['path'],
                trimmed_path,
                silence_thresh=silence_thresh,
                min_silence_len=min_silence_len,
                quality_preset=quality_preset
            )
            trimmed_clips.append({
                'original': clip['path'],
                'trimmed': trimmed_path,
                'score': clip.get('score', 0)
            })
            result_log += f"  ✅ Clip {i+1} trimmed\n"
        except Exception as e:
            # Use original if trim fails
            shutil.copy(clip['path'], trimmed_path)
            trimmed_clips.append({
                'original': clip['path'],
                'trimmed': trimmed_path,
                'score': clip.get('score', 0)
            })
            result_log += f"  ⚠️ Clip {i+1} - using original ({str(e)[:50]})\n"
    
    result_log += "\n"
    
    # =====================
    # STEP 3: Generate Captions
    # =====================
    progress(0.5, desc="Step 3/4: Generating captions...")
    result_log += "🎙️ STEP 3/4: Generating Captions\n"
    
    clips_with_captions = []
    
    for i, clip_data in enumerate(trimmed_clips):
        progress(0.5 + (0.3 * i / len(trimmed_clips)), desc=f"Captioning clip {i+1}/{len(trimmed_clips)}")
        
        video_path = clip_data['trimmed']
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        srt_path = os.path.join(CAPTIONS_DIR, f"{base_name}_captions.srt")
        
        try:
            # Transcribe
            segments = transcribe_video(
                video_path,
                model_size=model_size.lower(),
                language=language,
                word_timestamps=False
            )
            
            # Generate SRT
            generate_davinci_srt(
                video_path,
                srt_path,
                model_size=model_size.lower(),
                language=language
            )
            
            # Get video duration
            from moviepy.editor import VideoFileClip
            video = VideoFileClip(video_path)
            duration = video.duration
            video.close()
            
            clips_with_captions.append({
                'video_path': video_path,
                'start': 0,
                'end': duration,
                'caption_segments': [
                    {'start': seg['start'], 'end': seg['end'], 'text': seg['text']}
                    for seg in segments
                ],
                'srt_file': srt_path
            })
            
            result_log += f"  ✅ Clip {i+1} captions generated ({len(segments)} segments)\n"
            
        except Exception as e:
            # Add clip without captions
            try:
                from moviepy.editor import VideoFileClip
                video = VideoFileClip(video_path)
                duration = video.duration
                video.close()
            except:
                duration = 30.0
            
            clips_with_captions.append({
                'video_path': video_path,
                'start': 0,
                'end': duration,
                'caption_segments': [],
                'srt_file': None
            })
            result_log += f"  ❌ Clip {i+1} caption error: {str(e)[:50]}\n"
    
    result_log += "\n"
    
    # =====================
    # STEP 4: Generate XML
    # =====================
    progress(0.85, desc="Step 4/4: Generating XML...")
    result_log += "📝 STEP 4/4: Generating DaVinci Resolve XML\n"
    
    xml_path = os.path.join(XML_DIR, "complete_project.xml")
    
    try:
        generate_davinci_compound_xml(
            clips_with_captions,
            output_path=xml_path,
            project_name="AI Edited Complete Project"
        )
        result_log += f"  ✅ XML generated: complete_project.xml\n\n"
    except Exception as e:
        result_log += f"  ❌ XML error: {e}\n\n"
    
    # =====================
    # Create ZIP Package
    # =====================
    progress(0.95, desc="Creating ZIP package...")
    
    zip_path = os.path.join(OUTPUT_DIR, "complete_project.zip")
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Add trimmed videos
        for clip_data in trimmed_clips:
            if os.path.exists(clip_data['trimmed']):
                zipf.write(
                    clip_data['trimmed'],
                    f"videos/{os.path.basename(clip_data['trimmed'])}"
                )
        
        # Add SRT files
        for clip_data in clips_with_captions:
            if clip_data.get('srt_file') and os.path.exists(clip_data['srt_file']):
                zipf.write(
                    clip_data['srt_file'],
                    f"captions/{os.path.basename(clip_data['srt_file'])}"
                )
        
        # Add XML
        if os.path.exists(xml_path):
            zipf.write(xml_path, "complete_project.xml")
    
    progress(1.0, desc="Complete!")
    
    # Build final summary
    summary = "🎉 COMPLETE PIPELINE FINISHED!\n\n"
    summary += f"✅ Processed {len(trimmed_clips)} clips\n"
    summary += f"✅ Generated {sum(1 for c in clips_with_captions if c.get('srt_file'))} caption files\n"
    summary += f"✅ Created DaVinci Resolve project XML\n\n"
    summary += "📦 YOUR ZIP CONTAINS:\n"
    summary += "  - /videos/ - Trimmed video clips\n"
    summary += "  - /captions/ - SRT subtitle files\n"
    summary += "  - complete_project.xml - Import this in DaVinci\n\n"
    summary += "📖 IMPORT TO DAVINCI RESOLVE:\n"
    summary += "  File → Import → Timeline → Select complete_project.xml\n\n"
    summary += "-" * 50 + "\n"
    summary += result_log
    
    return summary, zip_path, xml_path


def process_videos(
    files: List[Any],
    operation: str,
    top_n: int,
    silence_thresh: int,
    min_silence_len: int,
    model_size: str,
    language: Optional[str],
    weight_visual: float,
    weight_audio: float,
    weight_content: float,
    weight_motion: float,
    project_name: str,
    video_quality: str,
    multi_clip_mode: str,
    generate_xml_option: bool,
    progress: gr.Progress = gr.Progress()
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Main processing function that routes to specific operations.
    """
    
    if operation == "Select Best Clips":
        return process_select_best_clips(
            files, top_n, weight_visual, weight_audio, 
            weight_content, weight_motion, progress
        )
    
    elif operation == "Remove Silence":
        result = process_remove_silence(
            files, silence_thresh, min_silence_len, top_n, video_quality, progress
        )
        
        # If generate XML option is checked, also generate XML
        if generate_xml_option and result[1]:
            xml_result = process_generate_xml(files, top_n, project_name, progress)
            return result[0] + "\n\n" + xml_result[0], result[1], xml_result[2]
        
        return result
    
    elif operation == "Generate Captions for DaVinci":
        result = process_generate_captions(
            files, model_size, language, top_n, progress
        )
        
        # If generate XML option is checked, also generate XML
        if generate_xml_option and result[1]:
            xml_result = process_generate_xml(files, top_n, project_name, progress)
            return result[0] + "\n\n" + xml_result[0], result[1], xml_result[2]
        
        return result
    
    elif operation == "Complete Pipeline (Clips → Trim → Captions → XML)":
        return process_complete_pipeline(
            files, top_n, silence_thresh, min_silence_len,
            model_size, language, weight_visual, weight_audio,
            weight_content, weight_motion, video_quality, multi_clip_mode, progress
        )
    
    else:
        return f"❌ Unknown operation: {operation}", None, None


# ============================================
# GRADIO INTERFACE
# ============================================

# Custom CSS for premium styling
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --primary-orange: #8A2908;
    --primary-orange-light: #FF8533;
    --dark-bg: #0D0D0D;
    --card-bg: rgba(20, 20, 20, 0.9);
    --text-primary: #FFFFFF;
    --text-secondary: #B0B0B0;
    
    /* User additions */
    --bg-primary: #000000;
    --bg-secondary: #1c1c1e;
    --bg-tertiary: #2c2c2e;
    --bg-elevated: #3a3a3c;
    --accent: #8A2908;
    --accent-light: #FF8533;
    --accent-glow: rgba(255, 107, 0, 0.3);
    --border-subtle: rgba(255, 255, 255, 0.1);
    --border-accent: rgba(255, 107, 0, 0.4);
}

/* Main container */
.gradio-container {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: linear-gradient(135deg, #0D0D0D 0%, #1a1a1a 50%, #0D0D0D 100%) !important;
    min-height: 100vh;
}

/* ══════════════════════════════════════════════════════════════
   HEADER - Gradient Accent
   ══════════════════════════════════════════════════════════════ */
.main-header {
    background: linear-gradient(180deg, 
        rgba(255, 107, 0, 0.08) 0%, 
        transparent 100%) !important;
    border: none !important;
    border-bottom: 1px solid var(--border-accent) !important;
    border-radius: 0 !important;
    padding: 2.5rem 2rem 2rem !important;
    margin-bottom: 2rem;
    text-align: center;
}
.main-header h1 {
    font-size: 2.75rem !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #8A2908 0%, #F5490F 50%, #FFB366 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem !important;
}
.main-header h3, .main-header p {
    color: var(--text-secondary) !important;
    font-weight: 400 !important;
}

/* Card/Box styling with glassmorphism */
.gr-box, .gr-form, .gr-panel {
    background: var(--card-bg) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 107, 0, 0.15) !important;
    border-radius: 12px !important;
    transition: all 0.3s ease;
}

.gr-box:hover, .gr-form:hover {
    border-color: rgba(255, 107, 0, 0.3) !important;
    box-shadow: 0 4px 20px rgba(255, 107, 0, 0.1);
}

/* Primary button styling */
.gr-button-primary {
    background: linear-gradient(135deg, #FF6B00, #FF8533) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 12px 32px !important;
    border-radius: 10px !important;
    transition: all 0.3s ease !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.gr-button-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(255, 107, 0, 0.4) !important;
}

/* Radio button styling */
.gr-radio label {
    background: rgba(255, 107, 0, 0.05);
    border: 1px solid rgba(255, 107, 0, 0.2);
    border-radius: 8px;
    padding: 10px 16px;
    transition: all 0.2s ease;
}

.gr-radio label:hover {
    background: rgba(255, 107, 0, 0.1);
    border-color: var(--primary-orange);
}

/* Accordion styling */
.glass-accordion {
    border: 1px solid rgba(255, 107, 0, 0.2) !important;
    background: rgba(255, 107, 0, 0.15) !important; /* Base orange tint */
    border-radius: 10px !important;
}

/* Accordion Header/Label Styling */
.glass-accordion > .label-wrap, .glass-accordion > button {
    background: rgba(255, 107, 0, 0.1) !important;
    border-radius: 10px 10px 0 0 !important;
}

/* General Input Styling (Matches File Upload) */
textarea, input[type="text"], input[type="number"], .gr-dropdown, .gr-input {
    background-color: rgba(255, 107, 0, 0.1) !important; 
    border: 1px solid rgba(255, 107, 0, 0.3) !important;
    color: white !important;
    border-radius: 8px !important;
}

/* Fix for dropdown arrow container */
.gr-dropdown .wrap-inner {
    background-color: transparent !important;
}

/* Slider styling */
input[type="range"]::-webkit-slider-thumb {
    background: var(--primary-orange) !important;
}

/* Text styling */
h1, h2, h3, h4, h5, h6 {
    color: var(--text-primary) !important;
}

p, span, label {
    color: var(--text-secondary) !important;
}

/* File upload area */
.custom-file-upload, .custom-file-upload .upload-container {
    border: 2px dashed rgba(0, 0, 0, 1) !important;
    background: rgba(255, 107, 0, 0.2) !important; /* Visible orange tint */
    border-radius: 12px !important;
}

.custom-file-upload:hover, .custom-file-upload .upload-container:hover {
    border-color: var(--primary-orange) !important;
    background: rgba(255, 107, 0, 0.3) !important;
}
"""

def create_app():
    """Create and configure the Gradio interface."""
    
    with gr.Blocks(
        title="AI Film Editor Pro",
        css=CUSTOM_CSS,
        theme=gr.themes.Base(
            primary_hue="orange",
            secondary_hue="gray",
            neutral_hue="gray",
        ).set(
            body_background_fill="#0D0D0D",
            body_background_fill_dark="#0D0D0D",
            button_primary_background_fill="#FF6B00",
            button_primary_background_fill_hover="#FF8533",
        )
    ) as app:
        
        # Header
        gr.Markdown(
            """
            # 🎬 AI Film Editor Pro
            ### DaVinci Resolve Edition
            *AI-powered video analysis • Auto-captioning • Silence removal • XML export*
            """,
            elem_classes=["main-header"]
        )
        
        with gr.Row():
            # Left column - Inputs
            with gr.Column(scale=1):
                files = gr.Files(
                    label="📁 Upload Videos (MP4, MOV, AVI, MKV)",
                    file_types=["video"],
                    file_count="multiple",
                    elem_classes=["custom-file-upload"]
                )
                
                gr.Markdown("*Supports batch processing of 50-100 videos*")
                
                operation = gr.Radio(
                    [
                        "Select Best Clips",
                        "Remove Silence",
                        "Generate Captions for DaVinci",
                        "Complete Pipeline (Clips → Trim → Captions → XML)"
                    ],
                    label="🎯 Select Operation",
                    value="Complete Pipeline (Clips → Trim → Captions → XML)",
                    info="Choose your editing workflow"
                )
                
                # Conditional XML generation checkbox (visible for Remove Silence and Generate Captions)
                generate_xml_option = gr.Checkbox(
                    label="📝 Also Generate XML Timeline",
                    value=False,
                    info="Create DaVinci Resolve timeline XML alongside output",
                    visible=False
                )
                
                # Multi-clip mode (visible only for Complete Pipeline with multiple clips)
                multi_clip_mode = gr.Radio(
                    ["Stack All Clips", "Best Clip Only"],
                    label="🎞️ Multi-Clip Mode",
                    value="Stack All Clips",
                    info="Stack All: Process all clips sequentially | Best Only: Use top-ranked clip",
                    visible=False
                )
                
                # Show/hide conditional options based on operation
                def update_visibility(op):
                    show_xml = op in ["Remove Silence", "Generate Captions for DaVinci"]
                    show_multiclip = op == "Complete Pipeline (Clips → Trim → Captions → XML)"
                    return gr.update(visible=show_xml), gr.update(visible=show_multiclip)
                
                operation.change(
                    fn=update_visibility,
                    inputs=[operation],
                    outputs=[generate_xml_option, multi_clip_mode]
                )
        
        # Parameters Row
        with gr.Row():
            with gr.Column():
                top_n = gr.Slider(
                    1, 100, value=10, step=1,
                    label="🏆 Number of Clips to Process",
                    info="How many clips to select/process"
                )
                
                project_name = gr.Textbox(
                    label="📋 Project Name",
                    value="AI Edited Project",
                    info="Name for the DaVinci Resolve project"
                )
        
        # Advanced Settings Accordions
        with gr.Accordion("🔇 Silence Removal & Video Settings", open=False, elem_classes=["glass-accordion"]):
            with gr.Row():
                silence_thresh = gr.Slider(
                    -60, -20, value=-40, step=1,
                    label="Silence Threshold (dB)",
                    info="Audio below this level is considered silence"
                )
                min_silence_len = gr.Slider(
                    50, 2000, value=500, step=50,
                    label="Minimum Silence Length (ms)",
                    info="Minimum gap to remove"
                )
            with gr.Row():
                video_quality = gr.Dropdown(
                    ["Ultra (Lossless)", "High", "Medium", "Low", "Tiny"],
                    value="Medium",
                    label="🎬 Output Video Quality",
                    info="Higher quality = larger file size. Ultra is lossless."
                )
        
        with gr.Accordion("🎙️ Caption Settings", open=False, elem_classes=["glass-accordion"]):
            with gr.Row():
                model_size = gr.Dropdown(
                    ["Tiny", "Base", "Small", "Medium", "Large"],
                    value="Base",
                    label="Whisper Model Size",
                    info="Larger = more accurate but slower"
                )
                language = gr.Dropdown(
                    ["Auto-detect", "en", "es", "fr", "de", "it", "pt", "zh", "ja", "ko", "hi", "bn"],
                    value="Auto-detect",
                    label="Language",
                    info="Select language or auto-detect"
                )
        
        with gr.Accordion("⚖️ Clip Scoring Weights", open=False, elem_classes=["glass-accordion"]):
            gr.Markdown("*Adjust how clips are scored. Values will be normalized.*")
            with gr.Row():
                weight_visual = gr.Slider(
                    0, 1, value=0.25, step=0.05,
                    label="Visual Quality (sharpness, brightness)"
                )
                weight_audio = gr.Slider(
                    0, 1, value=0.25, step=0.05,
                    label="Audio Energy"
                )
            with gr.Row():
                weight_content = gr.Slider(
                    0, 1, value=0.30, step=0.05,
                    label="Content (people, objects)"
                )
                weight_motion = gr.Slider(
                    0, 1, value=0.20, step=0.05,
                    label="Motion (dynamic scenes)"
                )
        

        
        # Process Button
        process_btn = gr.Button(
            "🚀 Start Processing",
            variant="primary",
            size="lg"
        )
        
        # Output Section
        with gr.Row():
            output_text = gr.Textbox(
                label="📊 Processing Log",
                lines=20,
                interactive=False
            )
        
        with gr.Row():
            download_main = gr.File(
                label="📥 Download Package (ZIP)",
                interactive=False
            )
            download_xml = gr.File(
                label="📥 Download XML (DaVinci Import)",
                interactive=False
            )
        
        # Wire up the button
        process_btn.click(
            fn=process_videos,
            inputs=[
                files, operation, top_n, silence_thresh, min_silence_len,
                model_size, language, weight_visual, weight_audio,
                weight_content, weight_motion, project_name,
                video_quality, multi_clip_mode, generate_xml_option
            ],
            outputs=[output_text, download_main, download_xml]
        )
        
        # Help Section
        gr.Markdown(
            """
            ---
            ### 📖 Quick Guide
            
            | Operation | Description |
            |-----------|-------------|
            | **Select Best Clips** | AI analyzes videos for visual quality, audio, content, and motion |
            | **Remove Silence** | Cuts out silent gaps for seamless speech |
            | **Generate Captions** | Creates SRT files using Whisper AI |
            | **Complete Pipeline** | All of the above in one go! |
            
            ### 🎯 Recommended Workflow
            
            1. Upload your raw video clips
            2. Select "Complete Pipeline"
            3. Choose **Multi-Clip Mode**: Stack All (process everything) or Best Only (top clip)
            4. Adjust video quality and settings if needed
            5. Click "Start Processing"
            6. Download the ZIP file
            7. Import `complete_project.xml` into DaVinci Resolve
            8. **Import subtitles**: Right-click timeline → Subtitles → Import Subtitle → Select .srt file
            
            ### 💡 Tips
            
            - **Video Quality**: Use "High" or "Ultra" for professional editing, "Low" or "Tiny" for quick previews
            - **For faster captions**: Use "Tiny" or "Base" Whisper models
            - **For better accuracy**: Use "Medium" or "Large" models
            - **Silence threshold**: Lower values (-50dB) are more aggressive at cutting silence
            - **Content weight**: Increase if your videos feature people prominently
            - **Multi-clip mode**: Use "Best Clip Only" to quickly find your best take
            
            ### ⚠️ DaVinci Resolve Import Notes
            
            - After importing XML, drag clips from Media Pool to timeline if needed
            - Captions must be imported separately via **Subtitles → Import Subtitle**
            - SRT files support full styling customization in DaVinci
            """
        )
    
    return app


# Create the app
app = create_app()


if __name__ == "__main__":
    # Ensure output directories exist
    ensure_output_dirs()
    
    # Launch the app
    app.launch(
        share=False,  # Set to True for public link
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )