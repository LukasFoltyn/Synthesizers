# Synthesizers

To enable GPU support in Docker, ensure the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) is installed on your system.

## Build Docker Images

From the project root directory, run the following commands to build each synthesizer image:

```bash
docker build -f F5-TTS/Dockerfile -t f5tts .
```
```bash
docker build -f XTTSv2/Dockerfile -t xttsv2 .
```
```bash
docker build -f YourTTS/Dockerfile -t yourtts .
```

## Running Synthesis
Once the images are built, you can synthesize audio using the following command:
```bash
python synthesize.py \
--model [f5tts|xttsv2|yourtts] \
--language [en|cz] \
--input_dir /absolute/path/to/ref/audios/folder \
--output_dir /absolute/path/to/output/folder \
--reference_utterances /absolute/path/to/ref/file \
--synthesis_transcripts /absolute/path/to/synthesis/file \
```
