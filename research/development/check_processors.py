import sys,time
from features import *
from transformers import CLIPImageProcessor
im=Image.fromarray(np.random.default_rng(42).integers(0,256,(217,253,3),dtype=np.uint8))
for alias in ('clip','dino','baseline','community','sdxl'):
 model,cfg,spec=load_model(alias,'mps')
 tensor=transform(im,spec)
 ref=(CLIPImageProcessor(**spec) if alias=='community' else AutoImageProcessor.from_pretrained(CACHE/alias if alias!='baseline' else 'prithivMLmods/Deep-Fake-Detector-v2-Model',local_files_only=True))
 ref=ref(images=im,return_tensors='pt')['pixel_values'][0]
 diff=(ref-tensor).abs().max().item()
 print(alias,'processor delta',diff,'size',tuple(tensor.shape),flush=True)
 assert diff<.001
 x=tensor.unsqueeze(0).repeat(16,1,1,1).to('mps')
 for i in range(3):
  start=time.perf_counter(); output=infer(model,alias,x,cfg).cpu(); elapsed=time.perf_counter()-start
 print('throughput',alias,16/elapsed,tuple(output.shape),flush=True)
 del model,x
 torch.mps.empty_cache()
