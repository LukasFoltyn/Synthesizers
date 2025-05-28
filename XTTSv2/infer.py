import os
import torch
import pandas as pd
import torchaudio
import argparse

from collections import defaultdict
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
from settings import IN_DIR, OUT_DIR, REF_FILE, SYNTHESIS_FILE, METADATA_FILE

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

  language = "cs" if args.language == "cz" else "en"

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
  with open(os.path.join(OUT_DIR, METADATA_FILE), "w") as metadata:
    for speaker_id, sentences in synth.items():
      for utterance_id, text in sentences:

        speaker_refs =  [os.path.join(IN_DIR, ref) for ref in references[speaker_id]]

        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
          audio_path=speaker_refs, gpt_cond_len=model.config.gpt_cond_len, max_ref_length=model.config.max_ref_len, sound_norm_refs=model.config.sound_norm_refs)

        out = model.inference(
              text=text,
              language=language,
              gpt_cond_latent=gpt_cond_latent,
              speaker_embedding=speaker_embedding,
              temperature=model.config.temperature,
              length_penalty=model.config.length_penalty,
              repetition_penalty=model.config.repetition_penalty,
              top_k=model.config.top_k,
              top_p=model.config.top_p,
          )

        wav = torch.tensor(out["wav"]).unsqueeze(0)

        filename = f"{utterance_id}.wav"
        outpath = os.path.join(OUT_DIR, filename)

        # LINE_TEMPLATE = {0:SPK_ID}|{1:FILE_NAME}|{2:FILE_PATH}|{3:DURATION}|{4:TOOL}|{5:LANG}|{6:GENDER}|{7:TYPE}|{8:ORIGIN}|{9:AUGMENTATION}
        metadata.write(f"{speaker_id}|{filename}|{outpath}|{wav.shape[1]/model.config.audio.output_sample_rate:.2f}|xttsv2|{args.language}|unknown|spoof|naboso|none\n")

        torchaudio.save(outpath, wav, model.config.audio.output_sample_rate)
