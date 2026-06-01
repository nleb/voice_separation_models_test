import os
import subprocess
import glob
import gc
import types
import torch
import torchaudio

DATA_DIR = "/workspace/data"
OUT_DIR = "/workspace/data/outputs"
HF_TOKEN = os.environ.get("HF_TOKEN")
os.makedirs(OUT_DIR, exist_ok=True)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".wma", ".aac"}


def find_audio_files():
    files = []
    for f in sorted(os.listdir(DATA_DIR)):
        ext = os.path.splitext(f)[1].lower()
        if ext in AUDIO_EXTENSIONS:
            files.append(os.path.join(DATA_DIR, f))
    return files


def run_cli_model(name, input_file, out_subdir, command):
    print(f"\n{'='*20} {name}: {os.path.basename(input_file)} {'='*20}")
    try:
        subprocess.run(command, check=True)
        print(f"[OK] {name} finished!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] {name} failed: {e}")
        return False


def show_gpu_memory(label=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        peak = torch.cuda.max_memory_allocated() / 1024**3
        tag = f" - {label}" if label else ""
        print(f"[GPU Memory{tag}] Allocated: {allocated:.2f}GB | Reserved: {reserved:.2f}GB | Peak: {peak:.2f}GB")


def create_lite_model(model_name="facebook/sam-audio-small", token=None):
    from sam_audio import SAMAudio, SAMAudioProcessor

    print(f"Loading {model_name}...")
    if token:
        model = SAMAudio.from_pretrained(model_name, token=token)
    else:
        model = SAMAudio.from_pretrained(model_name)
    processor = SAMAudioProcessor.from_pretrained(model_name)

    print("Optimizing model for low VRAM (AudioGhost lite mode)...")

    vision_dim = model.vision_encoder.dim if hasattr(model.vision_encoder, 'dim') else 1024

    del model.vision_encoder
    gc.collect()
    print("  - Removed vision_encoder")

    model._vision_encoder_dim = vision_dim

    def _get_video_features_lite(self, video, audio_features):
        B, T, _ = audio_features.shape
        return audio_features.new_zeros(B, self._vision_encoder_dim, T)

    model._get_video_features = types.MethodType(_get_video_features_lite, model)

    for attr in ['visual_ranker', 'text_ranker', 'span_predictor', 'span_predictor_transform']:
        if hasattr(model, attr) and getattr(model, attr) is not None:
            delattr(model, attr)
            setattr(model, attr, None)
            gc.collect()
            print(f"  - Removed {attr}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Model optimization complete!")
    return model, processor


def run_sam_audio_lite(input_file, stem_name):
    print(f"\n{'='*20} SAM-AUDIO (Lite): {os.path.basename(input_file)} {'='*20}")
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.bfloat16 if device == 'cuda' else torch.float32

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        show_gpu_memory("Before loading model")

        model, processor = create_lite_model(
            model_name="facebook/sam-audio-small",
            token=HF_TOKEN if HF_TOKEN else None,
        )
        model = model.eval().to(device, dtype)

        show_gpu_memory("After loading model")

        sample_rate = processor.audio_sampling_rate
        audio, orig_sr = torchaudio.load(input_file)
        if orig_sr != sample_rate:
            resampler = torchaudio.transforms.Resample(orig_sr, sample_rate)
            audio = resampler(audio)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)

        audio_duration = audio.shape[1] / sample_rate
        print(f"\nAudio duration: {audio_duration:.2f}s")

        CHUNK_DURATION = 25.0
        MAX_CHUNK_SAMPLES = int(sample_rate * CHUNK_DURATION)

        if audio.shape[1] > MAX_CHUNK_SAMPLES:
            print(f"Using chunking ({CHUNK_DURATION}s chunks)")
            audio_tensor = audio.squeeze(0).to(device, dtype)
            chunks = torch.split(audio_tensor, MAX_CHUNK_SAMPLES, dim=-1)
            total_chunks = len(chunks)

            out_target = []
            out_residual = []

            for i, chunk in enumerate(chunks):
                print(f"  Processing chunk {i+1}/{total_chunks}...")
                if chunk.shape[-1] < sample_rate:
                    print(f"  Skipping chunk {i+1} (too short)")
                    continue

                batch = processor(
                    audios=[chunk.unsqueeze(0)],
                    descriptions=["human speech"],
                ).to(device)

                with torch.inference_mode():
                    with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                        result = model.separate(batch, predict_spans=False, reranking_candidates=1)

                out_target.append(result.target[0].cpu())
                out_residual.append(result.residual[0].cpu())

                del batch, result
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            target_audio = torch.cat(out_target, dim=-1).clamp(-1, 1).float().unsqueeze(0)
            residual_audio = torch.cat(out_residual, dim=-1).clamp(-1, 1).float().unsqueeze(0)
            del out_target, out_residual, chunks, audio_tensor
        else:
            print("Processing as single batch")
            batch = processor(
                audios=[input_file],
                descriptions=["human speech"],
            ).to(device)

            with torch.inference_mode(), torch.autocast(device_type=device, dtype=dtype):
                result = model.separate(batch, predict_spans=False, reranking_candidates=1)

            target_audio = result.target[0].float().unsqueeze(0).cpu()
            residual_audio = result.residual[0].float().unsqueeze(0).cpu()
            del batch, result

        sam_out = os.path.join(OUT_DIR, "sam_audio", stem_name)
        os.makedirs(sam_out, exist_ok=True)
        torchaudio.save(os.path.join(sam_out, "target.wav"), target_audio, sample_rate)
        torchaudio.save(os.path.join(sam_out, "residual.wav"), residual_audio, sample_rate)

        show_gpu_memory("After separation")

        del model, target_audio, residual_audio
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        show_gpu_memory("After cleanup")
        print(f"[OK] SAM-Audio saved to {sam_out}")
        return True

    except Exception as e:
        print(f"[FAIL] SAM-Audio failed: {e}")
        return False


def process_file(input_file):
    stem = os.path.splitext(os.path.basename(input_file))[0]
    print(f"\n{'#'*60}")
    print(f"# Processing: {os.path.basename(input_file)}")
    print(f"{'#'*60}")

    demucs_out = os.path.join(OUT_DIR, "demucs", stem)
    mdx_out = os.path.join(OUT_DIR, "mdx_net", stem)
    mdx23c_out = os.path.join(OUT_DIR, "mdx23c", stem)

    run_cli_model("DEMUCS", input_file, demucs_out, [
        "demucs", "-n", "htdemucs_ft", "--two-stems", "vocals",
        input_file, "-o", demucs_out,
    ])

    run_cli_model("MDX-NET", input_file, mdx_out, [
        "audio-separator", input_file,
        "-m", "UVR-MDX-NET-Voc_FT.onnx",
        "--output_dir", mdx_out,
    ])

    run_cli_model("MDX23C", input_file, mdx23c_out, [
        "audio-separator", input_file,
        "-m", "MDX23C-8KFFT-InstVoc_HQ.ckpt",
        "--output_dir", mdx23c_out,
    ])

    # TODO: Uncomment when HF token is ready and sam-audio is installed in Dockerfile
    # run_sam_audio_lite(input_file, stem)


if __name__ == "__main__":
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    files = find_audio_files()
    if not files:
        print(f"\nERROR: No audio files found in {DATA_DIR}/")
        print(f"Place .wav, .mp3, .flac, or .ogg files in the data/ folder.")
        exit(1)

    print(f"\nFound {len(files)} audio file(s):")
    for f in files:
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"  - {os.path.basename(f)} ({size_mb:.1f} MB)")

    # TODO: Remove this when SAM-Audio is enabled
    print("\n[SKIP] SAM-Audio — install pending HF token (see Dockerfile TODO)")

    for f in files:
        process_file(f)

    print(f"\n{'='*20} ALL TESTS COMPLETE {'='*20}")
    print(f"Outputs saved to: {OUT_DIR}/")
    print(f"  demucs/<filename>/")
    print(f"  mdx_net/<filename>/")
    print(f"  mdx23c/<filename>/")
