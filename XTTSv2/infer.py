import os
import torch
import pandas as pd
import torchaudio
import argparse

from collections import defaultdict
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
  
  args = parser.parse_args()

  OUT_DIR = "./workspace/out"
  IN_DIR = "./workspace/in"
  REF_FILE = "./workspace/reference_utterances.txt"
  SYNTHESIS_FILE = "./workspace/synthesis_transcripts.txt"
  LANGUAGE = "cs" if args.language == "cz" else "en"

  # parse the the reference file
  df = pd.read_csv(REF_FILE, skiprows=1, sep=r"\s\|\s", names=['speaker_id', 'ref_files'])
  df['ref_files'] = df['ref_files'].str.split()
  
  references = df.set_index('speaker_id')['ref_files'].to_dict()

  # parse the synthesis file
  df = pd.read_csv(SYNTHESIS_FILE, skiprows=1, sep=r"\s\|\s", names=['utterance_id', 'speaker_id', 'text'])
  
  synth = defaultdict(list)
  for _, row in df.iterrows():
    synth[row['speaker_id']].append((row['utterance_id'], row['text']))

  # load model
  model = load_model(args.language)

  # generate the utterances
  for speaker_id, sentences in synth.items():
    for utterance_id, text in sentences:
      
      speaker_refs = references[speaker_id]

      gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=speaker_refs, gpt_cond_len=model.config.gpt_cond_len, max_ref_length=model.config.max_ref_len, sound_norm_refs=model.config.sound_norm_refs)
    
      out = model.inference(
            text=text,
            language=LANGUAGE,
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=model.config.temperature,
            length_penalty=model.config.length_penalty,
            repetition_penalty=model.config.repetition_penalty,
            top_k=model.config.top_k,
            top_p=model.config.top_p,
        )
    
      wav = torch.tensor(out["wav"]).unsqueeze(0)
      outpath = os.path.join(OUT_DIR, f"{utterance_id}.wav")

      torchaudio.save(outpath, wav, model.config.output_sample_rate)
