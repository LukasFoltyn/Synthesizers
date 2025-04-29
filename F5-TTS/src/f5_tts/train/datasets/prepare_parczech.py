import os
import sys
import random
import json
import itertools

sys.path.append(os.getcwd())

import soundfile as sf
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
from datasets.arrow_writer import ArrowWriter

def deal_with_audio_dir(audio_dir):
    sub_result = defaultdict(list)
    vocab_set = set()
    audio_lists = list(audio_dir.rglob("*.wav"))

    for recording in audio_lists:
        transcription_path = recording.with_suffix(".prt")
        speaker_path = recording.with_suffix(".speakers")

        with open(transcription_path, "r") as f:
            transcription = f.read().strip().lower()

        with open(speaker_path, "r") as f:
            speaker = f.read().strip()

        # filter out too short/long recordings
        duration = sf.info(recording).duration
        if duration < 0.4 or duration > 30:
            continue

        # ĺ -> l - error in transcription
        # ů -> ú - same pronunciation
        transcription = transcription.replace("ĺ", "l").replace("ů", "ú")
        
        sub_result[speaker].append({"audio_path": str(recording), "text": transcription , "duration": duration})
        vocab_set.update(list(transcription))
    
    return sub_result, vocab_set

def main():
    result = defaultdict(list)
    text_vocab_set = set()

    executor = ProcessPoolExecutor()
    futures = []

    # each process/thread should deal with one directory
    for subset in tqdm(SUB_SETS):
        dataset_subset_path = Path(os.path.join(dataset_dir, subset))
        if dataset_subset_path.is_dir():
                futures.append(executor.submit(deal_with_audio_dir, dataset_subset_path))
        else:
            print(f"Skipping {dataset_subset_path}.. not a directory!")

    # wait for all the processes to finish and collect the results
    for future in tqdm(futures, total=len(futures)):
        sub_result, vocab_set = future.result()

        # merge the dictionary
        for spk, recs in sub_result.items():
            result[spk].extend(recs)

        text_vocab_set.update(vocab_set)
    
    executor.shutdown()

    random.seed(42)
    np.random.seed(42)

    limit_per_speaker = 2000
    for spk, recs in result.items():
        if len(recs) > limit_per_speaker:
            result[spk] = random.sample(recs, limit_per_speaker)

    result = list(itertools.chain(*result.values()))

    np.random.shuffle(result)

    durations = [ rec["duration"] for rec in result ]

    # save preprocessed dataset to disk
    if not os.path.exists(f"{save_dir}"):
        os.makedirs(f"{save_dir}")
    print(f"\nSaving to {save_dir} ...")

    with ArrowWriter(path=f"{save_dir}/raw.arrow") as writer:
        for line in tqdm(result, desc="Writing to raw.arrow ..."):
            writer.write(line)
        writer.finalize()

    # dump a json separately saving duration in case for DynamicBatchSampler case
    with open(f"{save_dir}/duration.json", "w", encoding="utf-8") as f:
        json.dump({"duration": durations}, f, ensure_ascii=False)

    # vocab map, i.e. tokenizer
    with open(f"{save_dir}/vocab.txt", "w") as f:
        for vocab in sorted(text_vocab_set):
            f.write(vocab + "\n")

    print(f"\nFor {dataset_name}, sample count: {len(result)}")
    print(f"For {dataset_name}, vocab size is: {len(text_vocab_set)}")
    print(f"For {dataset_name}, total {sum(durations)/3600:.2f} hours")

if __name__ == "__main__":
    
    SUB_SETS = [""] # ["2018", "2019", "2020", "2021"]
    dataset_dir = "/mnt/matylda5/xfolty17/data/danusenerudova" # "/mnt/matylda5/xfolty17/data/parczech-3.0"
    dataset_name = f"DN_{'_'.join(SUB_SETS)}_char"
    save_dir = str(files("f5_tts").joinpath("../../")) + f"/data/{dataset_name}"

    print(f"\nPrepare for {dataset_name}, will save to {save_dir}\n")

    main()
