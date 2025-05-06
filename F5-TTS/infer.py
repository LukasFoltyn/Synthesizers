import argparse
import os

import soundfile as sf

from hydra.utils import get_class
from omegaconf import OmegaConf

from f5_tts.infer.utils_infer import (
  mel_spec_type,
  target_rms,
  cross_fade_duration,
  nfe_step,
  cfg_strength,
  sway_sampling_coef,
  speed,
  fix_duration,
  device,
  infer_process,
  load_model,
  load_vocoder,
  preprocess_ref_audio_text,
  remove_silence_for_generated_wav,
)

def infer(args):

  output_dir = args["output_dir"]

  os.makedirs(output_dir, exist_ok=True)

  ref_audio, ref_text = preprocess_ref_audio_text(args["ref_audio"], args["ref_text"])

  with open(args["sentences_file"], "r") as sentence_f:
    if args["language"] == "cz":
      sentences = [line.strip().lower().replace("ů", "ú") for line in sentence_f]
    else:
      sentences = sentence_f.readlines()
  
  for i, gen_text in enumerate(sentences):
    print(f"Generating {i+1}/{len(sentences)}...")

    ref_audio_ = ref_audio
    ref_text_ = ref_text
    gen_text_ = gen_text.strip()

    final_wave, final_sr, _ = infer_process(
      ref_audio_,
      ref_text_,
      gen_text_,
      ema_model,
      vocoder,
      mel_spec_type=mel_spec_type,
      target_rms=target_rms,
      cross_fade_duration=cross_fade_duration,
      nfe_step=nfe_step,
      cfg_strength=cfg_strength,
      sway_sampling_coef=sway_sampling_coef,
      speed=speed,
      fix_duration=fix_duration,
      device=device,
    )
    
    with open(os.path.join(output_dir, f"sample_{i}.wav"), "wb") as f:
      sf.write(f.name, final_wave, final_sr)
      if args["remove_silence"]:
        remove_silence_for_generated_wav(f.name)

if __name__ == "__main__":
  parser = argparse.ArgumentParser(
    description="F5-TTS inference.\n",
  )
  parser.add_argument(
    "--language",
    type=str,
    choices=["en", "cz"],
    required=True,
    help="Target language for synthesis.",
  )
  parser.add_argument(
    "--ref_audio",
    type=str,
    required=True,
    help="The reference audio file.",
  )
  parser.add_argument(
    "--ref_text",
    type=str,
    required=True,
    help="The transcriptfor the reference audio.",
  )
  parser.add_argument(
    "--sentences_file",
    type=str,
    required=True,
    help="Path to the file containing sentences to generate.",
  )
  parser.add_argument(
    "--output_dir",
    type=str,
    required=True,
    help="The path to output folder.",
  )

  args = parser.parse_args()

  ckpt_file = f"./checkpoints/{args.language}/model.safetensors"
  vocab_file = f"./checkpoints/{args.language}/vocab.txt"
  model_cfg_path = f"./checkpoints/{args.language}/F5TTS_v1_Base.yaml"
  
  model_cfg = OmegaConf.load(model_cfg_path)
  
  model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
  model_arch = model_cfg.model.arch

  vocoder_name = model_cfg.model.mel_spec.mel_spec_type

  vocoder = load_vocoder(
    vocoder_name=vocoder_name, 
    is_local=model_cfg.model.vocoder.is_local, 
    local_path=model_cfg.model.vocoder.local_path, 
    device=device
  )

  ema_model = load_model(
    model_cls,
    model_arch, 
    ckpt_file, 
    mel_spec_type=vocoder_name,
    vocab_file=vocab_file,
    device=device
  )

  infer(vars(args))
