import argparse
import os
import pandas as pd
import soundfile as sf

from hydra.utils import get_class
from omegaconf import OmegaConf
from collections import defaultdict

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
)

from settings import IN_DIR, OUT_DIR, REF_FILE, SYNTHESIS_FILE, METADATA_FILE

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
  with open(os.path.join(OUT_DIR, METADATA_FILE), "w") as metadata:
    for speaker_id, sentences in synth.items():
      for utterance_id, gen_text in sentences:

        speaker_refs =  [os.path.join(IN_DIR, ref) for ref in references[speaker_id]]

        # the czech model was trained this way
        # only lowercase and no "ů" letter just "ú" instead
        if args.language == "cz":
          gen_text = gen_text.lower().replace("ů", "ú")
          # ref_text = ref_text.lower().replace("ů", "ú")

        # use only the first reference utterance
        # the ref text leave empty for now !TODO!
        ref_audio, ref_text = preprocess_ref_audio_text(speaker_refs[0], "") 

        wav, sr, _ = infer_process(
          ref_audio,
          ref_text,
          gen_text,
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

        filename = f"{utterance_id}.wav"
        outpath = os.path.join(OUT_DIR, filename)

        # LINE_TEMPLATE = {0:SPK_ID}|{1:FILE_NAME}|{2:FILE_PATH}|{3:DURATION}|{4:TOOL}|{5:LANG}|{6:GENDER}|{7:TYPE}|{8:ORIGIN}|{9:AUGMENTATION}
        metadata.write(f"{speaker_id}|{filename}|{outpath}|{len(wav)/sr:.2f}|f5tts|{args.language}|unknown|spoof|naboso|none\n")

        sf.write(outpath, wav, sr)
