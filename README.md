# gpu-tests

testing video generation models on cloud gpus

## setup

pip install -r requirements.txt

## usage

python ltx_test.py

tested on nvidia t4 (15gb). uses 8-bit t5 quantization and separate prompt encoding to avoid ram oom, saves output to out.mp4.
