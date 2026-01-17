# Deploying AI Film Editor to Hugging Face Spaces

This guide will walk you through deploying your AI Film Editor Pro application to Hugging Face Spaces so it can be accessed from anywhere.

## Prerequisites

1.  **Hugging Face Account**: [Sign up here](https://huggingface.co/join) if you don't have one.
2.  **Your Code**: The files in your current `AI_Film` folder.

---

## Step 1: Create a New Space

1.  Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2.  **Space Name**: Enter a name (e.g., `ai-film-editor-pro`).
3.  **License**: Choose `MIT` or `OpenRAIL`.
4.  **SDK**: Select **Gradio**.
5.  **Hardware**:
    *   **CPU Basic (Free)**: Good for testing UI, but video processing/Whisper will be slow.
    *   **ZeroGPU (Free/Quota)**: Better for AI models.
    *   **Nvidia T4 (Paid)**: Recommended for serious video processing performance.
6.  **Visibility**: Choose Public or Private.
7.  Click **Create Space**.

---

## Step 2: Prepare Your Files

I have automatically created the necessary config files for you in this folder:
*   `requirements.txt` (Python libraries)
*   `packages.txt` (System tool: ffmpeg)

**Files you need to upload:**
Upload ALL of these from your project folder:
1.  `app.py`
2.  `audio_processor.py`
3.  `caption_generator.py`
4.  `clip_selector.py`
5.  `xml_generator.py`
6.  `requirements.txt`
7.  `packages.txt`
8.  Any logo image files (if applicable)

---

## Step 3: Upload to Hugging Face

1.  In your new Space, click the **Files** tab.
2.  Click **Add file** > **Upload files**.
3.  Drag and drop all the files listed above.
4.  Commit the changes.

---

## Step 4: Watch it Build

1.  Click the **App** tab.
2.  You will see a "Building" status. This takes a few minutes.
3.  Once it says **Running**, your app is live!

---

## Important Notes

*   **Model Downloads**: The first time you run a process, the server will download the Whisper/YOLO models.
*   **Storage**: Files saved to `outputs/` are temporary and vanish if the Space restarts.
*   **Public Links**: You do NOT need `share=True` in your code on Spaces. The Space URL is public.

## Troubleshooting

- **Error: "ffmpeg not found"**: Ensure you uploaded `packages.txt`.
- **Build Fails**: Check the "Logs" tab.
