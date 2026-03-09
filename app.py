
import os
import torch
import gradio as gr
from TTS.api import TTS

import whisper
from pydub import AudioSegment, effects
import noisereduce as nr
import numpy as np
import tempfile
import soundfile as sf

print("⏳ Loading XTTSv2 model... This may take a while on the first run as it downloads the model.")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️ Using device: {device}")

# Load the TTS model
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
xtts_model = tts.synthesizer.tts_model  # direct access to XTTSv2 model
print("✅ Model loaded successfully!")

# Load Whisper model for transcription
whisper_model = whisper.load_model("base")
print("✅ Whisper model loaded for transcription!")

# Voice profiles directory
VOICES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_voices")
os.makedirs(VOICES_DIR, exist_ok=True)

# Supported languages in XTTSv2
LANGUAGES = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Polish": "pl",
    "Turkish": "tr",
    "Russian": "ru",
    "Dutch": "nl",
    "Czech": "cs",
    "Arabic": "ar",
    "Chinese": "zh-cn"
}


def transcribe_reference_audio(ref1, ref2, ref3):
    """Transcribe the first available reference audio."""
    for ref in [ref1, ref2, ref3]:
        if ref:
            try:
                result = whisper_model.transcribe(ref)
                return result["text"]
            except Exception as e:
                return f"Transcription error: {str(e)}"
    return "No reference audio provided."


def preprocess_audio(audio_path):
    """Clean reference audio: mono, 22050Hz, noise reduction, silence trimming, normalize loudness."""
    audio = AudioSegment.from_file(audio_path)
    # Convert to mono
    audio = audio.set_channels(1)
    # Resample to 22050 Hz (XTTSv2 native rate)
    audio = audio.set_frame_rate(22050)
    # Normalize loudness to -20 dBFS for consistent volume
    target_dBFS = -20.0
    change_in_dBFS = target_dBFS - audio.dBFS
    audio = audio.apply_gain(change_in_dBFS)
    # Trim silence from edges
    trimmed = effects.strip_silence(audio, silence_len=300, silence_thresh=audio.dBFS - 16)
    if len(trimmed) < 1000:  # fallback if trimming removed too much
        trimmed = audio
    # Noise reduction
    samples = np.array(trimmed.get_array_of_samples()).astype(np.float32)
    reduced = nr.reduce_noise(y=samples, sr=trimmed.frame_rate, prop_decrease=0.6)
    # Convert back to AudioSegment
    processed = AudioSegment(
        reduced.astype(np.int16).tobytes(),
        frame_rate=trimmed.frame_rate,
        sample_width=2,  # 16-bit
        channels=1
    )
    # Save to temp file
    temp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    processed.export(temp.name, format='wav')
    return temp.name


# Emotion presets: each maps to (pitch_semitones, gain_dB, speed_factor, compress, bass_boost, reverb_mix)
EMOTION_PRESETS = {
    "Neutral": {"pitch": 0, "gain": 0, "speed": 1.0, "compress": False, "bass_boost": False, "reverb": False},
    "Aggressive": {"pitch": -1, "gain": 5, "speed": 1.1, "compress": True, "bass_boost": True, "reverb": False},
    "Powerful": {"pitch": -2, "gain": 4, "speed": 0.95, "compress": True, "bass_boost": True, "reverb": True},
    "Energetic": {"pitch": 1, "gain": 3, "speed": 1.15, "compress": True, "bass_boost": False, "reverb": False},
    "Calm": {"pitch": 0, "gain": -2, "speed": 0.9, "compress": False, "bass_boost": False, "reverb": True},
    "Dark / Intense": {"pitch": -3, "gain": 3, "speed": 0.9, "compress": True, "bass_boost": True, "reverb": True},
    "Loud / Shouting": {"pitch": 1, "gain": 8, "speed": 1.05, "compress": True, "bass_boost": False, "reverb": False},
    "Whispery": {"pitch": 0, "gain": -4, "speed": 0.85, "compress": False, "bass_boost": False, "reverb": True},
}


def pitch_shift(audio, semitones):
    """Shift pitch by semitones using sample rate manipulation."""
    if semitones == 0:
        return audio
    # Pitch shift by changing playback rate then resampling
    rate_factor = 2 ** (semitones / 12.0)
    # Change frame rate to shift pitch
    shifted = audio._spawn(audio.raw_data, overrides={
        "frame_rate": int(audio.frame_rate * rate_factor)
    })
    # Resample back to original frame rate to maintain duration
    shifted = shifted.set_frame_rate(audio.frame_rate)
    return shifted


def apply_emotion(audio_path, emotion_name):
    """Apply emotion-based audio effects."""
    preset = EMOTION_PRESETS.get(emotion_name, EMOTION_PRESETS["Neutral"])
    audio = AudioSegment.from_file(audio_path)

    # Pitch shift
    if preset["pitch"] != 0:
        audio = pitch_shift(audio, preset["pitch"])

    # Speed adjustment (via frame rate trick)
    if preset["speed"] != 1.0:
        new_rate = int(audio.frame_rate * preset["speed"])
        audio = audio._spawn(audio.raw_data, overrides={"frame_rate": new_rate})
        audio = audio.set_frame_rate(24000)  # resample back

    # Bass boost
    if preset["bass_boost"]:
        audio = audio.low_pass_filter(3000)

    # Compression
    if preset["compress"]:
        audio = effects.compress_dynamic_range(audio)

    # Gain
    if preset["gain"] != 0:
        audio = audio.apply_gain(preset["gain"])

    # Reverb (simple echo)
    if preset["reverb"]:
        echo = audio.apply_gain(-8)
        audio = audio.overlay(echo, position=50)

    temp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    audio.export(temp.name, format='wav')
    return temp.name


def apply_postprocessing(audio_path, eq=False, compress=False, reverb=False):
    audio = AudioSegment.from_file(audio_path)
    if eq:
        audio = audio.low_pass_filter(3000).high_pass_filter(100)
    if compress:
        audio = effects.compress_dynamic_range(audio)
    if reverb:
        audio = audio.overlay(audio.reverse().fade_in(100).fade_out(100).apply_gain(-10), position=100)
    temp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    audio.export(temp.name, format='wav')
    return temp.name


def get_saved_voices():
    """List all saved voice profiles."""
    voices = []
    if os.path.exists(VOICES_DIR):
        for f in os.listdir(VOICES_DIR):
            if f.endswith(".pth"):
                voices.append(f.replace(".pth", ""))
    return voices


def save_voice_profile(profile_name, ref1, ref2, ref3, gpt_cond_len, gpt_cond_chunk_len, preprocess):
    """Save voice conditioning latents to a file for reuse."""
    if not profile_name or not profile_name.strip():
        raise gr.Error("Please enter a profile name (e.g. 'Bane', 'Morgan Freeman').")

    ref_audios = [r for r in [ref1, ref2, ref3] if r]
    if not ref_audios:
        raise gr.Error("Please upload at least one reference audio to create a voice profile.")

    profile_name = profile_name.strip()
    # Sanitize filename
    safe_name = "".join(c for c in profile_name if c.isalnum() or c in " -_").strip()
    if not safe_name:
        raise gr.Error("Invalid profile name.")

    try:
        if preprocess:
            processed_refs = [preprocess_audio(r) for r in ref_audios]
        else:
            processed_refs = ref_audios

        gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
            audio_path=processed_refs,
            gpt_cond_len=int(gpt_cond_len),
            gpt_cond_chunk_len=int(gpt_cond_chunk_len),
            max_ref_length=60,
            sound_norm_refs=True,
        )

        save_path = os.path.join(VOICES_DIR, f"{safe_name}.pth")
        torch.save({
            "gpt_cond_latent": gpt_cond_latent.cpu(),
            "speaker_embedding": speaker_embedding.cpu(),
            "name": profile_name,
        }, save_path)

        # Return updated dropdown choices
        voices = get_saved_voices()
        return (
            f"✅ Voice profile '{profile_name}' saved successfully!",
            gr.update(choices=["-- None (use reference audio) --"] + voices, value=safe_name)
        )
    except Exception as e:
        raise gr.Error(f"Error saving voice profile: {str(e)}")


def generate_voice(text, ref1, ref2, ref3, saved_voice, language, export_format,
                   temperature, top_p, top_k, repetition_penalty, speed,
                   gpt_cond_len, gpt_cond_chunk_len,
                   emotion, eq, compress, reverb, preprocess):
    if not text:
        raise gr.Error("Please enter some text to generate.")

    lang_code = LANGUAGES[language]
    output_wav = "output.wav"
    output_file = f"output.{export_format}"

    try:
        # Check if using a saved voice profile
        use_saved = saved_voice and saved_voice != "-- None (use reference audio) --"

        if use_saved:
            profile_path = os.path.join(VOICES_DIR, f"{saved_voice}.pth")
            if not os.path.exists(profile_path):
                raise gr.Error(f"Voice profile '{saved_voice}' not found.")
            data = torch.load(profile_path, map_location=device)
            gpt_cond_latent = data["gpt_cond_latent"].to(device)
            speaker_embedding = data["speaker_embedding"].to(device)
        else:
            # Collect all provided reference audios
            ref_audios = [r for r in [ref1, ref2, ref3] if r]
            if not ref_audios:
                raise gr.Error("Please upload reference audio or select a saved voice profile.")

            if preprocess:
                processed_refs = [preprocess_audio(r) for r in ref_audios]
            else:
                processed_refs = ref_audios

            gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
                audio_path=processed_refs,
                gpt_cond_len=int(gpt_cond_len),
                gpt_cond_chunk_len=int(gpt_cond_chunk_len),
                max_ref_length=60,
                sound_norm_refs=True,
            )

        # Generate with fine-tuned parameters
        result = xtts_model.inference(
            text=text,
            language=lang_code,
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            speed=float(speed),
            enable_text_splitting=True,
        )

        wav = result["wav"]
        # Save output at 24kHz (XTTSv2 native output rate)
        sf.write(output_wav, wav, 24000)

        # Apply emotion effects
        if emotion and emotion != "Neutral":
            processed_output = apply_emotion(output_wav, emotion)
        else:
            processed_output = output_wav

        # Apply additional post-processing if selected
        if eq or compress or reverb:
            processed_output = apply_postprocessing(processed_output, eq, compress, reverb)

        # Convert to selected format if needed
        if export_format != "wav":
            audio = AudioSegment.from_wav(processed_output)
            if export_format == "mp3":
                audio.export(output_file, format="mp3")
            elif export_format == "flac":
                audio.export(output_file, format="flac")
            return output_file
        else:
            return processed_output
    except Exception as e:
        raise gr.Error(f"Error generating audio: {str(e)}")

# Create the Gradio Interface
with gr.Blocks(title="🎙️ Voice Cloning Studio (XTTSv2)") as demo:
    gr.Markdown("# 🎙️ Professional Voice Cloning Studio")
    gr.Markdown("""
**Tips for best voice cloning results:**
- Upload **10-30 seconds** of clean audio (no background music/noise)
- Upload **multiple clips** for better accuracy — the model averages them
- Use clear speech, consistent volume, single speaker only
- Lower temperature = closer to reference voice (more predictable)
- Higher `gpt_cond_len` = more of your audio is used for voice matching
""")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Voice Source")
            gr.Markdown("**Option A: Use a saved voice profile**")
            saved_voice = gr.Dropdown(
                choices=["-- None (use reference audio) --"] + get_saved_voices(),
                value="-- None (use reference audio) --",
                label="Saved Voice Profile",
                info="Select a saved voice — no reference audio needed"
            )

            gr.Markdown("**Option B: Upload reference audio**")
            gr.Markdown("*Upload 1-3 clips for best results. More = better match.*")
            ref_audio1 = gr.Audio(label="Reference Voice 1", type="filepath")
            ref_audio2 = gr.Audio(label="Reference Voice 2 (optional)", type="filepath")
            ref_audio3 = gr.Audio(label="Reference Voice 3 (optional)", type="filepath")

            preprocess = gr.Checkbox(label="🔧 Preprocess audio (noise reduction, normalize)", value=True)

            gr.Markdown("**Save current voice as profile:**")
            profile_name = gr.Textbox(label="Profile Name", placeholder="e.g. Bane, Morgan Freeman...")
            save_profile_btn = gr.Button("💾 Save Voice Profile", variant="secondary")
            save_status = gr.Textbox(label="Save Status", interactive=False, lines=1)

            gr.Markdown("### 2. Output Language")
            language = gr.Dropdown(
                choices=list(LANGUAGES.keys()),
                value="English",
                label="Target Language"
            )

            gr.Markdown("### 3. Export Format")
            export_format = gr.Dropdown(
                choices=["wav", "mp3", "flac"],
                value="wav",
                label="Download Format"
            )

            gr.Markdown("### 4. Emotion / Style")
            emotion = gr.Dropdown(
                choices=list(EMOTION_PRESETS.keys()),
                value="Neutral",
                label="Emotion Preset",
                info="Adds pitch, speed, loudness & effects for emotional delivery"
            )

            gr.Markdown("### 5. Post-Processing (Optional)")
            eq = gr.Checkbox(label="Equalization (Bass/Treble Boost)")
            compress = gr.Checkbox(label="Compression (Reduce Dynamic Range)")
            reverb = gr.Checkbox(label="Reverb (Echo Effect)")

        with gr.Column(scale=2):
            gr.Markdown("### 6. Text to Speak")
            text_input = gr.Textbox(
                label="Input Text",
                placeholder="Enter the text you want the cloned voice to say...",
                lines=5
            )

            transcription_output = gr.Textbox(
                label="Reference Audio Script (auto-detected)",
                interactive=False,
                lines=3
            )

            gr.Markdown("### 7. Voice Cloning Quality Settings")
            with gr.Row():
                temperature = gr.Slider(
                    minimum=0.01, maximum=1.0, value=0.3, step=0.01,
                    label="Temperature",
                    info="Lower = more like reference voice (0.1-0.3 recommended)"
                )
                speed = gr.Slider(
                    minimum=0.5, maximum=2.0, value=1.0, step=0.05,
                    label="Speed",
                    info="1.0 = normal speed"
                )
            with gr.Row():
                top_p = gr.Slider(
                    minimum=0.1, maximum=1.0, value=0.85, step=0.01,
                    label="Top-P (nucleus sampling)",
                    info="Lower = more focused/accurate voice"
                )
                top_k = gr.Slider(
                    minimum=1, maximum=100, value=50, step=1,
                    label="Top-K",
                    info="Lower = less random, more precise"
                )
            with gr.Row():
                repetition_penalty = gr.Slider(
                    minimum=1.0, maximum=15.0, value=5.0, step=0.5,
                    label="Repetition Penalty",
                    info="Higher = less repetition/silence"
                )
                gpt_cond_len = gr.Slider(
                    minimum=3, maximum=60, value=30, step=1,
                    label="Conditioning Length (seconds)",
                    info="How much of your reference audio to analyze (max = best)"
                )
            gpt_cond_chunk_len = gr.Slider(
                minimum=3, maximum=30, value=6, step=1,
                label="Conditioning Chunk Length (seconds)",
                info="Process reference in chunks of this size"
            )

            with gr.Row():
                gr.Markdown("**Presets:**")
                btn_accurate = gr.Button("🎯 Most Accurate", size="sm")
                btn_balanced = gr.Button("⚖️ Balanced", size="sm")
                btn_creative = gr.Button("🎨 Creative", size="sm")

            generate_btn = gr.Button("🗣️ Generate Cloned Voice", variant="primary", size="lg")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 8. Output")
            audio_output = gr.Audio(label="Generated Audio")
            download_btn = gr.File(label="Download Audio", interactive=False)

    # Preset buttons
    def preset_most_accurate():
        return 0.15, 0.7, 20, 5.0, 1.0, 60, 6
    def preset_balanced():
        return 0.3, 0.85, 50, 5.0, 1.0, 30, 6
    def preset_creative():
        return 0.7, 0.95, 80, 2.0, 1.0, 15, 6

    preset_outputs = [temperature, top_p, top_k, repetition_penalty, speed, gpt_cond_len, gpt_cond_chunk_len]
    btn_accurate.click(fn=preset_most_accurate, outputs=preset_outputs)
    btn_balanced.click(fn=preset_balanced, outputs=preset_outputs)
    btn_creative.click(fn=preset_creative, outputs=preset_outputs)

    # Save voice profile
    save_profile_btn.click(
        fn=save_voice_profile,
        inputs=[profile_name, ref_audio1, ref_audio2, ref_audio3,
                gpt_cond_len, gpt_cond_chunk_len, preprocess],
        outputs=[save_status, saved_voice]
    )

    # Auto-transcribe when first reference audio is uploaded
    ref_audio1.change(
        fn=transcribe_reference_audio,
        inputs=[ref_audio1, ref_audio2, ref_audio3],
        outputs=[transcription_output]
    )

    # Generate and return
    def generate_and_return(text, ref1, ref2, ref3, saved_voice, language, export_format,
                            temperature, top_p, top_k, repetition_penalty, speed,
                            gpt_cond_len, gpt_cond_chunk_len,
                            emotion, eq, compress, reverb, preprocess):
        output_path = generate_voice(
            text, ref1, ref2, ref3, saved_voice, language, export_format,
            temperature, top_p, top_k, repetition_penalty, speed,
            gpt_cond_len, gpt_cond_chunk_len,
            emotion, eq, compress, reverb, preprocess
        )
        preview_path = "output.wav" if os.path.exists("output.wav") else output_path
        return preview_path, output_path

    generate_btn.click(
        fn=generate_and_return,
        inputs=[text_input, ref_audio1, ref_audio2, ref_audio3, saved_voice,
                language, export_format,
                temperature, top_p, top_k, repetition_penalty, speed,
                gpt_cond_len, gpt_cond_chunk_len,
                emotion, eq, compress, reverb, preprocess],
        outputs=[audio_output, download_btn]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
