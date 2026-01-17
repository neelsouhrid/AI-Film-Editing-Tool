# How to Remove Whisper Models from Your Mac

This tutorial explains how to clean up Whisper AI models from your Mac to free up disk space.

## Where Are Whisper Models Stored?

Whisper models are cached in your home directory:
```
~/.cache/whisper/
```

## Model Sizes

| Model | Approximate Size |
|-------|-----------------|
| tiny | ~75 MB |
| base | ~145 MB |
| small | ~465 MB |
| medium | ~1.5 GB |
| large | ~2.9 GB |
| large-v2 | ~2.9 GB |
| large-v3 | ~2.9 GB |

---

## Option 1: Remove All Whisper Models

To delete ALL cached Whisper models:

```bash
rm -rf ~/.cache/whisper/
```

This will remove the entire whisper cache folder. Models will be re-downloaded when needed.

---

## Option 2: Remove Specific Models

### Step 1: List Downloaded Models

```bash
ls -lh ~/.cache/whisper/
```

Example output:
```
-rw-r--r--  1 user  staff   145M Jan 15 10:00 base.pt
-rw-r--r--  1 user  staff   2.9G Jan 16 14:30 large-v3.pt
-rw-r--r--  1 user  staff   1.5G Jan 16 12:00 medium.pt
```

### Step 2: Delete Specific Model

To delete only the large model (~2.9 GB):
```bash
rm ~/.cache/whisper/large*.pt
```

To delete only the medium model (~1.5 GB):
```bash
rm ~/.cache/whisper/medium*.pt
```

To delete tiny and base (keep larger ones):
```bash
rm ~/.cache/whisper/tiny*.pt ~/.cache/whisper/base*.pt
```

---

## Option 3: Check Disk Space Used

See how much space Whisper is using:

```bash
du -sh ~/.cache/whisper/
```

---

## Important Notes

⚠️ **Models will re-download automatically** - If you use a model size after deleting it, Whisper will download it again automatically.

💡 **Keep one model** - We recommend keeping at least the "base" model (~145 MB) for quick transcriptions.

🔄 **Safe to delete** - Deleting these models won't break anything. They're just cached downloads.

---

## Quick Commands Summary

```bash
# See what's cached
ls -lh ~/.cache/whisper/

# Check total size
du -sh ~/.cache/whisper/

# Delete the large model only (saves ~2.9 GB)
rm ~/.cache/whisper/large*.pt

# Delete ALL models
rm -rf ~/.cache/whisper/

# Delete everything EXCEPT base model
find ~/.cache/whisper/ -name "*.pt" ! -name "base*" -delete
```

---

## After Cleanup

After running the app again, you may see the Whisper model downloading if you select a model size that's no longer cached. This is normal behavior.
