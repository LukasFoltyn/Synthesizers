import argparse
import subprocess
import time

from datetime import datetime
from settings import IN_DIR, OUT_DIR, REF_FILE, SYNTHESIS_FILE

if __name__ == "__main__":
  parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="Script for generating synthetic data from multiple TTS models."
  )
  parser.add_argument(
    "--model",
    type=str,
    required=True,
    choices=["yourtts", "xttsv2", "f5tts"],
    help="Available text to speech models.",
  )
  parser.add_argument(
    "--language",
    type=str,
    required=True,
    choices=["en", "cz"],
    help="Target language for synthesis.",
  )
  parser.add_argument(
    "--output_dir",
    type=str,
    required=True,
    help="Path to the output folder, where the generated utterances will be saved.",
  )
  parser.add_argument(
    "--input_dir",
    type=str,
    required=True,
    help="Path to the input folder, where the reference utterances are located.",
  ),
  parser.add_argument(
    "--reference_utterances",
    type=str,
    required=True,
    help="""
      File containing speaker reference utterances in following format:
      .
      .
      .
      <speaker_id> | <path_to_audio_file_1> <path_to_audio_file_2> ...
      <speaker_id> | <path_to_audio_file_1> <path_to_audio_file_2> ...
      .
      .
      .
      """,
  )
  parser.add_argument(
    "--synthesis_transcripts",
    type=str,
    required=True,
    help=""" 
      File containing sentences to be generated in following format:
      .
      .
      .
      <utterance_id> | <speaker_id> | <text_to_synthesize>
      <utterance_id> | <speaker_id> | <text_to_synthesize>
      .
      .
      .
      """
  )
  parser.add_argument(
    "--use-cuda",
    action='store_true',
    help="Use NVIDIA available GPU for synthesis (the compatibility with docker must be checked). If not set, CPU will be used.",
  )

  args = parser.parse_args()

  timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
  stdout_log = f'stdout_{timestamp}.log'
  stderr_log = f'stderr_{timestamp}.log'

  time_start = time.time()
  print("Starting synthesis...")

  with open(stdout_log, 'w') as stdout_f, open(stderr_log, 'w') as stderr_f:
    try: 
      subprocess.run([
        "docker", "run", "--rm", 
        "-v", f"{args.output_dir}:{OUT_DIR}",
        "-v", f"{args.input_dir}:{IN_DIR}", 
        "-v", f"{args.reference_utterances}:{REF_FILE}", 
        "-v", f"{args.synthesis_transcripts}:{SYNTHESIS_FILE}"
        ] + (["--gpus", "all"] if args.use_cuda else []) + [ 
        args.model,
        "python", "infer.py",
        "--language", args.language,
      ], stderr=stderr_f, stdout=stdout_f, check=True)
    except subprocess.CalledProcessError as _:
      print(f"Error during synthesis. For more details check {stderr_log} or {stdout_log}.")  

  time_end = time.time()
  hours_duration = (time_end - time_start) / 3600

  print(f"Synthesis completed in {hours_duration:.2f} hours.")
