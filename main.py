"""
AI Film Editor Pro - Main Pipeline Orchestrator
================================================
Command-line interface for batch video processing.
Runs the complete editing pipeline without the GUI.
"""

import argparse
import os
import sys
import logging
from pathlib import Path
from typing import List, Optional
import zipfile
import shutil

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def find_videos(input_path: str, extensions: List[str] = None) -> List[str]:
    """
    Find video files in path or directory.
    
    Args:
        input_path: File or directory path
        extensions: List of valid extensions (default: common video formats)
    
    Returns:
        List of video file paths
    """
    if extensions is None:
        extensions = ['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v']
    
    videos = []
    
    if os.path.isfile(input_path):
        if any(input_path.lower().endswith(ext) for ext in extensions):
            videos.append(input_path)
    elif os.path.isdir(input_path):
        for file in os.listdir(input_path):
            file_path = os.path.join(input_path, file)
            if os.path.isfile(file_path):
                if any(file.lower().endswith(ext) for ext in extensions):
                    videos.append(file_path)
    
    return sorted(videos)


def run_select_clips(
    video_paths: List[str],
    output_dir: str,
    top_n: int = 10,
    **kwargs
) -> List[dict]:
    """Run clip selection operation."""
    from clip_selector import select_best_clips, get_clip_analysis_summary
    
    logger.info(f"Analyzing {len(video_paths)} videos for quality...")
    
    best_clips = select_best_clips(
        video_paths,
        top_n=top_n,
        progress_callback=lambda s, p: logger.info(f"  {s}")
    )
    
    # Print summary
    print("\n" + get_clip_analysis_summary(best_clips))
    
    # Save results
    import json
    results_path = os.path.join(output_dir, "clip_analysis.json")
    with open(results_path, 'w') as f:
        json.dump([{
            'rank': c['rank'],
            'path': c['path'],
            'score': round(c['score'], 2),
            'breakdown': {k: round(v, 2) for k, v in c['breakdown'].items()}
        } for c in best_clips], f, indent=2)
    
    logger.info(f"Results saved to: {results_path}")
    
    return best_clips


def run_remove_silence(
    video_paths: List[str],
    output_dir: str,
    silence_thresh: int = -40,
    min_silence_len: int = 500,
    **kwargs
) -> List[str]:
    """Run silence removal operation."""
    from audio_processor import batch_remove_silence
    
    videos_dir = os.path.join(output_dir, "trimmed")
    os.makedirs(videos_dir, exist_ok=True)
    
    logger.info(f"Removing silence from {len(video_paths)} videos...")
    
    results = batch_remove_silence(
        video_paths,
        videos_dir,
        silence_thresh=silence_thresh,
        min_silence_len=min_silence_len,
        progress_callback=lambda s, p: logger.info(f"  {s}")
    )
    
    successful = [r['output'] for r in results if r['status'] == 'success']
    failed = [r for r in results if r['status'] != 'success']
    
    logger.info(f"Trimmed {len(successful)} videos")
    if failed:
        logger.warning(f"Failed: {len(failed)} videos")
        for r in failed:
            logger.warning(f"  - {os.path.basename(r['input'])}: {r['error']}")
    
    return successful


def run_generate_captions(
    video_paths: List[str],
    output_dir: str,
    model_size: str = "base",
    language: Optional[str] = None,
    **kwargs
) -> List[str]:
    """Run caption generation operation."""
    from caption_generator import batch_generate_captions
    
    captions_dir = os.path.join(output_dir, "captions")
    os.makedirs(captions_dir, exist_ok=True)
    
    logger.info(f"Generating captions for {len(video_paths)} videos...")
    logger.info(f"Whisper model: {model_size}")
    
    results = batch_generate_captions(
        video_paths,
        captions_dir,
        model_size=model_size,
        language=language,
        generate_json=True,
        progress_callback=lambda s, p: logger.info(f"  {s}")
    )
    
    srt_files = [r['srt'] for r in results if r['status'] == 'success']
    
    logger.info(f"Generated {len(srt_files)} SRT files in: {captions_dir}")
    
    return srt_files


def run_generate_xml(
    video_paths: List[str],
    output_dir: str,
    project_name: str = "AI Edited Project",
    **kwargs
) -> str:
    """Run XML generation operation."""
    from xml_generator import generate_davinci_timeline_xml
    
    xml_path = os.path.join(output_dir, f"{project_name.replace(' ', '_')}.xml")
    
    clips_info = [{'path': p} for p in video_paths]
    
    logger.info(f"Generating DaVinci XML for {len(video_paths)} clips...")
    
    generate_davinci_timeline_xml(
        clips_info,
        output_path=xml_path,
        project_name=project_name
    )
    
    logger.info(f"XML saved: {xml_path}")
    
    return xml_path


def run_complete_pipeline(
    video_paths: List[str],
    output_dir: str,
    top_n: int = 10,
    silence_thresh: int = -40,
    min_silence_len: int = 500,
    model_size: str = "base",
    language: Optional[str] = None,
    project_name: str = "AI Edited Project",
    **kwargs
) -> str:
    """Run complete editing pipeline."""
    from clip_selector import select_best_clips
    from audio_processor import remove_silence_from_video
    from caption_generator import transcribe_video, generate_davinci_srt
    from xml_generator import generate_davinci_compound_xml
    
    videos_dir = os.path.join(output_dir, "videos")
    captions_dir = os.path.join(output_dir, "captions")
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(captions_dir, exist_ok=True)
    
    # =====================
    # Step 1: Select Best Clips
    # =====================
    logger.info("=" * 50)
    logger.info("STEP 1/4: Selecting best clips...")
    
    try:
        best_clips = select_best_clips(video_paths, top_n=top_n)
        logger.info(f"  Selected {len(best_clips)} clips")
    except Exception as e:
        logger.warning(f"  Selection failed: {e}")
        best_clips = [{'path': p, 'score': 0} for p in video_paths[:top_n]]
    
    # =====================
    # Step 2: Remove Silence
    # =====================
    logger.info("=" * 50)
    logger.info("STEP 2/4: Removing silence...")
    
    trimmed_clips = []
    for i, clip in enumerate(best_clips):
        base_name = os.path.basename(clip['path'])
        name, ext = os.path.splitext(base_name)
        trimmed_path = os.path.join(videos_dir, f"trimmed_{i+1}_{name}{ext}")
        
        try:
            remove_silence_from_video(
                clip['path'],
                trimmed_path,
                silence_thresh=silence_thresh,
                min_silence_len=min_silence_len
            )
            trimmed_clips.append(trimmed_path)
            logger.info(f"  ✅ Clip {i+1}/{len(best_clips)} trimmed")
        except Exception as e:
            shutil.copy(clip['path'], trimmed_path)
            trimmed_clips.append(trimmed_path)
            logger.warning(f"  ⚠️ Clip {i+1} using original: {e}")
    
    # =====================
    # Step 3: Generate Captions
    # =====================
    logger.info("=" * 50)
    logger.info("STEP 3/4: Generating captions...")
    
    clips_with_captions = []
    
    for i, video_path in enumerate(trimmed_clips):
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        srt_path = os.path.join(captions_dir, f"{base_name}_captions.srt")
        
        try:
            segments = transcribe_video(
                video_path,
                model_size=model_size,
                language=language,
                word_timestamps=False
            )
            
            generate_davinci_srt(video_path, srt_path, model_size=model_size, language=language)
            
            from moviepy.editor import VideoFileClip
            video = VideoFileClip(video_path)
            duration = video.duration
            video.close()
            
            clips_with_captions.append({
                'video_path': video_path,
                'start': 0,
                'end': duration,
                'caption_segments': [
                    {'start': s['start'], 'end': s['end'], 'text': s['text']}
                    for s in segments
                ],
                'srt_file': srt_path
            })
            
            logger.info(f"  ✅ Clip {i+1}/{len(trimmed_clips)} captioned ({len(segments)} segments)")
            
        except Exception as e:
            logger.warning(f"  ❌ Clip {i+1} caption failed: {e}")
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
    
    # =====================
    # Step 4: Generate XML
    # =====================
    logger.info("=" * 50)
    logger.info("STEP 4/4: Generating DaVinci XML...")
    
    xml_path = os.path.join(output_dir, f"{project_name.replace(' ', '_')}.xml")
    
    try:
        generate_davinci_compound_xml(
            clips_with_captions,
            output_path=xml_path,
            project_name=project_name
        )
        logger.info(f"  ✅ XML saved: {xml_path}")
    except Exception as e:
        logger.error(f"  ❌ XML generation failed: {e}")
    
    # =====================
    # Create ZIP
    # =====================
    logger.info("=" * 50)
    logger.info("Creating ZIP package...")
    
    zip_path = os.path.join(output_dir, "complete_project.zip")
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for video_path in trimmed_clips:
            if os.path.exists(video_path):
                zipf.write(video_path, f"videos/{os.path.basename(video_path)}")
        
        for clip in clips_with_captions:
            if clip.get('srt_file') and os.path.exists(clip['srt_file']):
                zipf.write(clip['srt_file'], f"captions/{os.path.basename(clip['srt_file'])}")
        
        if os.path.exists(xml_path):
            zipf.write(xml_path, os.path.basename(xml_path))
    
    logger.info(f"✅ ZIP package: {zip_path}")
    
    # Summary
    logger.info("=" * 50)
    logger.info("🎉 PIPELINE COMPLETE!")
    logger.info(f"   Clips processed: {len(trimmed_clips)}")
    logger.info(f"   Captions generated: {sum(1 for c in clips_with_captions if c.get('srt_file'))}")
    logger.info(f"   Output directory: {output_dir}")
    logger.info(f"   ZIP package: {zip_path}")
    
    return zip_path


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="AI Film Editor Pro - Command Line Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --input videos/ --operation complete --top-n 10
  python main.py --input video.mp4 --operation captions --model medium
  python main.py --input videos/ --operation select --top-n 20
  python main.py --input videos/ --operation silence --silence-thresh -35
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input video file or directory containing videos'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='outputs',
        help='Output directory (default: outputs/)'
    )
    
    parser.add_argument(
        '--operation', '-op',
        choices=['select', 'silence', 'captions', 'xml', 'complete'],
        default='complete',
        help='Operation to perform (default: complete)'
    )
    
    parser.add_argument(
        '--top-n',
        type=int,
        default=10,
        help='Number of top clips to process (default: 10)'
    )
    
    parser.add_argument(
        '--silence-thresh',
        type=int,
        default=-40,
        help='Silence threshold in dB (default: -40)'
    )
    
    parser.add_argument(
        '--min-silence-len',
        type=int,
        default=500,
        help='Minimum silence length in ms (default: 500)'
    )
    
    parser.add_argument(
        '--model',
        choices=['tiny', 'base', 'small', 'medium', 'large'],
        default='base',
        help='Whisper model size (default: base)'
    )
    
    parser.add_argument(
        '--language',
        default=None,
        help='Language code for transcription (default: auto-detect)'
    )
    
    parser.add_argument(
        '--project-name',
        default='AI Edited Project',
        help='Project name for XML (default: "AI Edited Project")'
    )
    
    args = parser.parse_args()
    
    # Find video files
    video_paths = find_videos(args.input)
    
    if not video_paths:
        logger.error(f"No video files found in: {args.input}")
        sys.exit(1)
    
    logger.info(f"Found {len(video_paths)} video files")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Prepare kwargs
    kwargs = {
        'top_n': args.top_n,
        'silence_thresh': args.silence_thresh,
        'min_silence_len': args.min_silence_len,
        'model_size': args.model,
        'language': args.language,
        'project_name': args.project_name,
    }
    
    # Run operation
    if args.operation == 'select':
        run_select_clips(video_paths, args.output, **kwargs)
    
    elif args.operation == 'silence':
        run_remove_silence(video_paths, args.output, **kwargs)
    
    elif args.operation == 'captions':
        run_generate_captions(video_paths, args.output, **kwargs)
    
    elif args.operation == 'xml':
        run_generate_xml(video_paths, args.output, **kwargs)
    
    elif args.operation == 'complete':
        run_complete_pipeline(video_paths, args.output, **kwargs)
    
    logger.info("Done!")


if __name__ == "__main__":
    main()
