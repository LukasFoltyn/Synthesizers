FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

COPY checkpoints/ /F5-TTS/checkpoints/
COPY src/ /F5-TTS/src/
COPY requirements.txt /F5-TTS/
COPY infer.py /F5-TTS/
COPY ../settings.py /F5-TTS/

WORKDIR /F5-TTS

RUN pip install gdown \ 
    && gdown -O checkpoints/vocos-mel-24khz/pytorch_model.bin 18w_qGRvv9R9ph-DE22ZRMrCPrmZTbQ21 \
    && gdown -O checkpoints/en/model.safetensors 1sxIt_SE22ikgpd0BLF6Cmxsiumb8BNPQ \
    && gdown -O checkpoints/cz/model.safetensors 18Z3YZ19dhsrkb7pppiyAFIG79mGJkd5l

RUN pip install -r requirements.txt

ENV PYTHONPATH="/F5-TTS/src/:${PYTHONPATH}"

CMD ["/bin/bash"]
