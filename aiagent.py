"""
AI Agent Module
===============
AI-powered decision maker for video editing commands.
Uses natural language to determine editing operations.
"""

import os
from typing import Dict, Tuple, List, Optional, Any
import re


# Available editing functions and their parameters
AVAILABLE_FUNCTIONS = {
    'grayscale': {
        'description': 'Convert video to black and white',
        'params': [],
        'function': 'convert_to_grayscale'
    },
    'speed': {
        'description': 'Change video speed',
        'params': ['speed_factor'],
        'function': 'adjust_speed'
    },
    'text': {
        'description': 'Add text overlay',
        'params': ['text', 'position', 'duration'],
        'function': 'add_text_overlay'
    },
    'trim': {
        'description': 'Trim video to time range',
        'params': ['start_time', 'end_time'],
        'function': 'trim_video'
    },
    'denoise': {
        'description': 'Remove audio noise',
        'params': [],
        'function': 'remove_audio_noise'
    },
    'remove_silence': {
        'description': 'Remove silent portions',
        'params': ['silence_thresh'],
        'function': 'remove_silence_from_video'
    },
    'captions': {
        'description': 'Generate auto-captions',
        'params': ['model_size'],
        'function': 'generate_davinci_srt'
    },
    'analyze': {
        'description': 'Analyze video quality',
        'params': [],
        'function': 'analyze_clip_quality'
    }
}


def parse_user_command(user_prompt: str) -> Tuple[str, Dict[str, Any]]:
    """
    Parse user's natural language command to determine editing operation.
    
    Uses keyword matching and pattern recognition for basic intent detection.
    For advanced NLP, integrate with Gemini or GPT.
    
    Args:
        user_prompt: Natural language command from user
    
    Returns:
        Tuple of (function_name, parameters_dict)
    """
    prompt_lower = user_prompt.lower()
    
    # Pattern matching for common commands
    
    # Grayscale / Black and White
    if any(kw in prompt_lower for kw in ['grayscale', 'black and white', 'b&w', 'bw']):
        return 'grayscale', {}
    
    # Speed changes
    if 'speed' in prompt_lower or 'faster' in prompt_lower or 'slower' in prompt_lower:
        # Extract speed factor
        speed_match = re.search(r'(\d+\.?\d*)x?', prompt_lower)
        if speed_match:
            speed = float(speed_match.group(1))
        elif 'faster' in prompt_lower:
            speed = 1.5
        elif 'slower' in prompt_lower:
            speed = 0.5
        else:
            speed = 1.0
        return 'speed', {'speed_factor': speed}
    
    # Text overlay
    if 'text' in prompt_lower or 'title' in prompt_lower or 'subtitle' in prompt_lower:
        # Extract text content (between quotes)
        text_match = re.search(r'["\'](.+?)["\']', user_prompt)
        text = text_match.group(1) if text_match else "Title"
        
        # Extract position
        position = 'bottom'
        if 'top' in prompt_lower:
            position = 'top'
        elif 'center' in prompt_lower or 'middle' in prompt_lower:
            position = 'center'
        
        return 'text', {'text': text, 'position': position}
    
    # Trim
    if 'trim' in prompt_lower or 'cut' in prompt_lower:
        # Extract time values
        time_matches = re.findall(r'(\d+\.?\d*)\s*(?:s|sec|second)?', prompt_lower)
        if len(time_matches) >= 2:
            return 'trim', {
                'start_time': float(time_matches[0]),
                'end_time': float(time_matches[1])
            }
        return 'trim', {'start_time': 0, 'end_time': 10}
    
    # Denoise
    if 'noise' in prompt_lower or 'clean' in prompt_lower or 'denoise' in prompt_lower:
        return 'denoise', {}
    
    # Remove silence
    if 'silence' in prompt_lower or 'gaps' in prompt_lower or 'pauses' in prompt_lower:
        thresh = -40
        thresh_match = re.search(r'-?(\d+)\s*db', prompt_lower)
        if thresh_match:
            thresh = -int(thresh_match.group(1))
        return 'remove_silence', {'silence_thresh': thresh}
    
    # Captions
    if 'caption' in prompt_lower or 'subtitle' in prompt_lower or 'transcribe' in prompt_lower:
        model = 'base'
        if 'large' in prompt_lower:
            model = 'large'
        elif 'medium' in prompt_lower:
            model = 'medium'
        elif 'small' in prompt_lower:
            model = 'small'
        elif 'tiny' in prompt_lower:
            model = 'tiny'
        return 'captions', {'model_size': model}
    
    # Analyze
    if 'analyze' in prompt_lower or 'quality' in prompt_lower or 'score' in prompt_lower:
        return 'analyze', {}
    
    # Default: unknown command
    return 'unknown', {}


def execute_editing(video_path: str, user_prompt: str, output_dir: str = 'outputs') -> str:
    """
    Parse command and execute appropriate editing function.
    
    Args:
        video_path: Path to input video
        user_prompt: Natural language command
        output_dir: Directory for output files
    
    Returns:
        Path to edited video or result file
    """
    import film
    from audio_processor import remove_silence_from_video
    from caption_generator import generate_davinci_srt
    from clip_selector import analyze_clip_quality
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Parse command
    function_name, params = parse_user_command(user_prompt)
    
    # Generate output path
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    
    if function_name == 'grayscale':
        output_path = os.path.join(output_dir, f"{base_name}_bw.mp4")
        return film.convert_to_grayscale(video_path, output_path)
    
    elif function_name == 'speed':
        output_path = os.path.join(output_dir, f"{base_name}_speed.mp4")
        return film.adjust_speed(video_path, output_path, params.get('speed_factor', 1.0))
    
    elif function_name == 'text':
        output_path = os.path.join(output_dir, f"{base_name}_text.mp4")
        return film.add_text_overlay(
            video_path, 
            output_path, 
            params.get('text', 'Title'),
            position=params.get('position', 'bottom')
        )
    
    elif function_name == 'trim':
        output_path = os.path.join(output_dir, f"{base_name}_trimmed.mp4")
        return film.trim_video(
            video_path, 
            output_path,
            params.get('start_time', 0),
            params.get('end_time', 10)
        )
    
    elif function_name == 'denoise':
        output_path = os.path.join(output_dir, f"{base_name}_clean.mp4")
        return film.remove_audio_noise(video_path, output_path)
    
    elif function_name == 'remove_silence':
        output_path = os.path.join(output_dir, f"{base_name}_trimmed.mp4")
        return remove_silence_from_video(
            video_path, 
            output_path,
            silence_thresh=params.get('silence_thresh', -40)
        )
    
    elif function_name == 'captions':
        output_path = os.path.join(output_dir, f"{base_name}_captions.srt")
        return generate_davinci_srt(
            video_path, 
            output_path,
            model_size=params.get('model_size', 'base')
        )
    
    elif function_name == 'analyze':
        score, breakdown = analyze_clip_quality(video_path)
        result = f"Quality Score: {score:.1f}/100\n"
        result += f"Visual: {breakdown['visual']:.1f}\n"
        result += f"Audio: {breakdown['audio']:.1f}\n"
        result += f"Content: {breakdown['content']:.1f}\n"
        result += f"Motion: {breakdown['motion']:.1f}"
        
        # Save result
        result_path = os.path.join(output_dir, f"{base_name}_analysis.txt")
        with open(result_path, 'w') as f:
            f.write(result)
        return result_path
    
    else:
        raise ValueError(f"Unknown command: {user_prompt}")


def get_available_commands() -> str:
    """
    Get a list of available editing commands.
    
    Returns:
        Formatted string of available commands
    """
    lines = ["Available commands:", ""]
    for name, info in AVAILABLE_FUNCTIONS.items():
        params_str = ", ".join(info['params']) if info['params'] else "none"
        lines.append(f"  {name}: {info['description']} (params: {params_str})")
    return "\n".join(lines)


# Optional: Gemini/GPT integration for advanced NLP
def parse_with_llm(user_prompt: str, api_key: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """
    Parse command using LLM for better understanding.
    Requires API key for Gemini or OpenAI.
    
    Args:
        user_prompt: User's command
        api_key: API key for LLM service
    
    Returns:
        Tuple of (function_name, parameters)
    """
    if not api_key:
        # Fall back to keyword matching
        return parse_user_command(user_prompt)
    
    try:
        import google.generativeai as genai
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-pro')
        
        system_prompt = f"""
        You are a video editing assistant. Parse the user's command and return the editing function and parameters.
        
        Available functions:
        - grayscale: No parameters
        - speed: speed_factor (float)
        - text: text (string), position (top/center/bottom)
        - trim: start_time (float), end_time (float)
        - denoise: No parameters
        - remove_silence: silence_thresh (int, default -40)
        - captions: model_size (tiny/base/small/medium/large)
        - analyze: No parameters
        
        Return JSON with "function" and "params" keys.
        """
        
        response = model.generate_content(f"{system_prompt}\n\nUser command: {user_prompt}")
        
        import json
        result = json.loads(response.text)
        return result.get('function', 'unknown'), result.get('params', {})
        
    except Exception as e:
        print(f"LLM parsing failed: {e}, falling back to keyword matching")
        return parse_user_command(user_prompt)