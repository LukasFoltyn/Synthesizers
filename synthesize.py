import argparse
import subprocess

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

  args = parser.parse_args()

  subprocess.run([
    "docker", "run", "--rm", 
    "-v", f"{args.output_dir}:/workspace/out",
    "-v", f"{args.input_dir}:/workspace/in", 
    "-v", f"{args.reference_file}:/workspace/reference_utterances.txt", 
    "-v", f"{args.synthesis_file}:/workspace/synthesis_transcripts.txt", 
    "--gpus", "all", 
    args.model,
    "python", "infer.py",
    "--language", args.language,
  ])
