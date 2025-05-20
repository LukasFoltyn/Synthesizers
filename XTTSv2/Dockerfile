FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

RUN apt-get update \
    && apt-get install -y zip \ 
    && rm -rf /var/lib/apt/lists/*

COPY configs/ /XTTSv2/configs/
COPY TTS/ /XTTSv2/TTS/
COPY requirements.txt /XTTSv2/
COPY infer.py /XTTSv2/
COPY ../settings.py /XTTSv2/

WORKDIR /XTTSv2

RUN pip install gdown 
RUN gdown -O checkpoints.zip 1aGKu-7SgFXSBSr_kpy7OugYdUQL1vYEU
RUN unzip checkpoints.zip && rm checkpoints.zip 

RUN pip install -r requirements.txt

CMD ["/bin/bash"]
