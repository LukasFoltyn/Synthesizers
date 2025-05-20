FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

RUN apt-get update \
    && apt-get install -y zip \ 
    && rm -rf /var/lib/apt/lists/*

COPY configs/ /YourTTS/configs/
COPY TTS/ /YourTTS/TTS/
COPY requirements.txt /YourTTS/
COPY infer.py /YourTTS/
COPY ../settings.py /YourTTS/

WORKDIR /YourTTS

RUN pip install gdown 
RUN gdown -O checkpoints.zip 1O6WRFgzopUmOwU6yescwfqa185N5RPth
RUN unzip checkpoints.zip && rm checkpoints.zip 

RUN pip install -r requirements.txt

CMD ["/bin/bash"]
