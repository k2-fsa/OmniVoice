"""Single-item inference CLI for OmniVoice.

Generates audio from a single text input using voice cloning,
voice design, or auto voice.

Usage:
    # Voice cloning
    omnivoice-infer --model k2-fsa/OmniVoice \
        --text "Hello, this is a text for text-to-speech." \
        --ref_audio ref.wav --ref_text "Reference transcript." --output out.wav

    # Voice design
    omnivoice-infer --model k2-fsa/OmniVoice \
        --text "Hello, this is a text for text-to-speech." \
        --instruct "male, British accent" --output out.wav

    # Auto voice
    omnivoice-infer --model k2-fsa/OmniVoice \
        --text "Hello, this is a text for text-to-speech." --output out.wav
"""

import argparse
import logging
import os

import soundfile as sf
import torch

from omnivoice.models.omnivoice import OmniVoice, VoiceClonePrompt
from omnivoice.utils.common import get_best_device, str2bool


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OmniVoice single-item inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="k2-fsa/OmniVoice",
        help="Model checkpoint path or HuggingFace repo id.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Text to synthesize (optional when only exporting --save_prompt).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output WAV file path (required when --text is provided).",
    )
    parser.add_argument(
        "--lora_adapter",
        type=str,
        default=None,
        help="Path to a LoRA adapter directory (e.g. a LoRA training "
        "checkpoint) to apply on top of --model. Merged in-memory before "
        "generation.",
    )
    # Voice cloning
    parser.add_argument(
        "--ref_audio",
        type=str,
        default=None,
        help="Reference audio file path for voice cloning.",
    )
    parser.add_argument(
        "--ref_text",
        type=str,
        default=None,
        help="Reference text describing the reference audio.",
    )
    parser.add_argument(
        "--voice_clone_prompt",
        type=str,
        default=None,
        help="Path to a saved .pt VoiceClonePrompt preset (skips --ref_audio encoding).",
    )
    parser.add_argument(
        "--save_prompt",
        type=str,
        default=None,
        help="Export the voice clone prompt created from --ref_audio to a .pt preset file.",
    )
    # Voice design
    parser.add_argument(
        "--instruct",
        type=str,
        default=None,
        help="Style instruction for voice design mode.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language name (e.g. 'English') or code (e.g. 'en').",
    )
    # Generation parameters
    parser.add_argument("--num_step", type=int, default=32)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Fixed output duration in seconds. If set, overrides the "
        "model's duration estimation. The speed factor is automatically "
        "adjusted to match while preserving language-aware pacing.",
    )
    parser.add_argument("--t_shift", type=float, default=0.1)
    parser.add_argument("--denoise", type=str2bool, default=True)
    parser.add_argument(
        "--postprocess_output",
        type=str2bool,
        default=True,
    )
    parser.add_argument("--layer_penalty_factor", type=float, default=5.0)
    parser.add_argument("--position_temperature", type=float, default=5.0)
    parser.add_argument("--class_temperature", type=float, default=0.0)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use for inference. Auto-detected if not specified.",
    )
    return parser


def main():
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    logging.basicConfig(format=formatter, level=logging.INFO, force=True)

    args = get_parser().parse_args()
    if not args.text and not args.save_prompt:
        raise SystemExit(
            "Error: provide --text (to synthesize) and/or --save_prompt (to export a .pt preset)."
        )
    if args.text and not args.output:
        raise SystemExit("Error: --output is required when --text is provided.")

    device = args.device or get_best_device()
    logging.info(f"Loading model from {args.model} on {device} ...")
    model = OmniVoice.from_pretrained(
        args.model,
        device_map=device,
        dtype=torch.float16,
        optimize=not bool(args.lora_adapter),
    )

    if args.lora_adapter:
        from omnivoice.utils.lora import load_lora_adapter

        logging.info(f"Applying LoRA adapter from {args.lora_adapter} ...")
        model = load_lora_adapter(model, args.lora_adapter)
        model.optimize_for_inference()

    voice_prompt = None
    if args.voice_clone_prompt:
        logging.info(f"Loading voice preset from {args.voice_clone_prompt} ...")
        voice_prompt = VoiceClonePrompt.load(
            args.voice_clone_prompt, map_location="cpu"
        )
    elif args.save_prompt:
        if not args.ref_audio:
            raise SystemExit("Error: --ref_audio is required to export --save_prompt.")
        logging.info(f"Creating voice preset from {args.ref_audio} ...")
        voice_prompt = model.create_voice_clone_prompt(
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
        )
        out_dir = os.path.dirname(os.path.abspath(args.save_prompt))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        voice_prompt.save(args.save_prompt)
        logging.info(f"Saved voice preset to {args.save_prompt}")

    if not args.text:
        return

    logging.info(f"Generating audio for: {args.text[:80]}...")
    gen_kwargs = dict(
        text=args.text,
        language=args.language,
        instruct=args.instruct,
        duration=args.duration,
        num_step=args.num_step,
        guidance_scale=args.guidance_scale,
        speed=args.speed,
        t_shift=args.t_shift,
        denoise=args.denoise,
        postprocess_output=args.postprocess_output,
        layer_penalty_factor=args.layer_penalty_factor,
        position_temperature=args.position_temperature,
        class_temperature=args.class_temperature,
    )
    if voice_prompt is not None:
        gen_kwargs["voice_clone_prompt"] = voice_prompt
    else:
        gen_kwargs["ref_audio"] = args.ref_audio
        gen_kwargs["ref_text"] = args.ref_text

    audios = model.generate(**gen_kwargs)

    sf.write(args.output, audios[0], model.sampling_rate)
    logging.info(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
