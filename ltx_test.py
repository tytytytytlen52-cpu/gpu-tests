import torch
from diffusers import LTXPipeline
from diffusers.utils import export_to_video

model_id = "Lightricks/LTX-Video"
prompt = "drone shot of a neon city at night, wet asphalt, cyberpunk"
neg_prompt = "blurry, low quality, distorted, jittery"

dtype = torch.float16 if torch.cuda.is_available() else torch.float32

pipe = LTXPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    low_cpu_mem_usage=True
)

if torch.cuda.is_available():
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()

res = pipe(
    prompt=prompt,
    negative_prompt=neg_prompt,
    width=512,
    height=320,
    num_frames=65,
    num_inference_steps=25
).frames[0]

export_to_video(res, "out.mp4", fps=24)
print("done")
