# gpu-tests

testing video generation models on cloud gpus

## setup

pip install torch diffusers transformers accelerate imageio[ffmpeg] sentencepiece

## usage

python ltx_test.py

tested on nvidia t4 (15gb). uses sequential cpu offload to avoid ram oom, saves output to out.mp4.
