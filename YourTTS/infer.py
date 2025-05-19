import argparse
import pandas as pd
import os
import torch

from collections import defaultdict
from TTS.utils.synthesizer import Synthesizer

if __name__ == "__main__":
  parser = argparse.ArgumentParser (
    description="YourTTS inference.\n",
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
  LANGUAGE = args.language
  
  # load model
  synthesizer = Synthesizer(
    tts_checkpoint=f"./checkpoints/model_{LANGUAGE}.pth",
    tts_config_path=f"./configs/config_{LANGUAGE}.json",
    use_cuda=torch.cuda.is_available(),
  )

  # parse the the reference file
  df = pd.read_csv(REF_FILE, skiprows=1, sep=r"\s\|\s", names=['speaker_id', 'ref_files'])
  df['ref_files'] = df['ref_files'].str.split()
  
  references = df.set_index('speaker_id')['ref_files'].to_dict()

  # parse the synthesis file
  df = pd.read_csv(SYNTHESIS_FILE, skiprows=1, sep=r"\s\|\s", names=['utterance_id', 'speaker_id', 'text'])
  
  synth = defaultdict(list)
  for _, row in df.iterrows():
    synth[row['speaker_id']].append((row['utterance_id'], row['text']))
  
  # generate the utterances
  for speaker_id, sentences in synth.items():
    for utterance_id, text in sentences:
      
      speaker_refs = references[speaker_id]
      
      wav = synthesizer.tts(
        text=text,
        language_name=LANGUAGE,
        speaker_wavs=speaker_refs,
      ) 
  
      outpath = os.path.join(OUT_DIR, f"{utterance_id}.wav")
      
      synthesizer.save_wav(wav, outpath)
