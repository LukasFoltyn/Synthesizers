import os
import torch
import torchaudio
import argparse

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

def load_model(language):
  print("Loading model...")

  checkpoint = f"./checkpoints/model_{language}.pth"
  config_path = "./configs/config.json"
  vocab_path = "./configs/vocab.json"
  
  config = XttsConfig()
  config.load_json(config_path)
  model = Xtts.init_from_config(config)
  
  model.load_checkpoint(config, checkpoint_path=checkpoint, vocab_path=vocab_path, use_deepspeed=False)
  
  if torch.cuda.is_available():
    model.cuda()

  print("Model loaded successfully.")

  return model

# ------------------------------------------------------------------------------ #

SAMPLING_RATE = 24000

if __name__ == "__main__":
  parser = argparse.ArgumentParser (
    description="XTTSv2 inference.\n",
  )
  parser.add_argument(
    "--language",
    type=str,
    choices=["en", "cz"],
    required=True,
    help="Target language for synthesis.",
  )
  parser.add_argument(
    "--output_dir",
    type=str,
    required=True,
    help="The path to output folder.",
  )
  parser.add_argument(
    "--ref_audio",
    type=str,
    required=True,
    help="The reference audio file.",
  )
  parser.add_argument(
    "--sentences_file",
    type=str,
    required=True,
    help="Path to the file containing sentences to be generated.",
  )

  args = parser.parse_args()

  language = "cs" if args.language == "cz" else "en"
  output_dir = args.output_dir

  # read the sentences file - each line is a sentence
  with open(args.sentences_file, "r") as sentence_f:
    sentences = [line.strip().replace(".", "") for line in sentence_f]

  model = load_model(args.language)

  # create output directory
  os.makedirs(output_dir, exist_ok=True)

  gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
      audio_path=[args.ref_audio], gpt_cond_len=model.config.gpt_cond_len, max_ref_length=model.config.max_ref_len, sound_norm_refs=model.config.sound_norm_refs)

  # with open(os.path.join(output_dir,"metadata.txt"), "w") as metadata:
  for i, sentence in enumerate(sentences):
    out = model.inference(
          text=sentence,
          language=language,
          gpt_cond_latent=gpt_cond_latent,
          speaker_embedding=speaker_embedding,
          temperature=model.config.temperature,
          length_penalty=model.config.length_penalty,
          repetition_penalty=model.config.repetition_penalty,
          top_k=model.config.top_k,
          top_p=model.config.top_p,
      )
    
    
    final_wave = torch.tensor(out["wav"])
    
    file_name = f"sample_{i}.wav"
    file_save_path = os.path.join(output_dir, file_name)

    print(f"Saving generated audio file as {file_save_path}")
    torchaudio.save(file_save_path, final_wave.unsqueeze(0), SAMPLING_RATE)
