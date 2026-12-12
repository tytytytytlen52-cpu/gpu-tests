import gc
import torch
from diffusers import LTXPipeline
from diffusers.utils import export_to_video

model_id = "Lightricks/LTX-Video"
prompt = "drone shot of a neon city at night, wet asphalt, cyberpunk"
neg_prompt = "blurry, low quality, distorted, jittery"

text_pipe = LTXPipeline.from_pretrained(
    model_id,
    transformer=None,
    vae=None,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
).to("cuda")

with torch.no_grad():
    p_emb, p_mask, n_emb, n_mask = text_pipe.encode_prompt(
        prompt=prompt,
        negative_prompt=neg_prompt,
        device="cuda"
    )

del text_pipe
gc.collect()
torch.cuda.empty_cache()

pipe = LTXPipeline.from_pretrained(
    model_id,
    text_encoder=None,
    tokenizer=None,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
).to("cuda")

pipe.vae.enable_tiling()

res = pipe(
    prompt_embeds=p_emb,
    prompt_attention_mask=p_mask,
    negative_prompt_embeds=n_emb,
    negative_prompt_attention_mask=n_mask,
    width=512,
    height=320,
    num_frames=65,
    num_inference_steps=25
).frames[0]

export_to_video(res, "out.mp4", fps=24)
print("done")
