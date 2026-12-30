# Video-generation feasibility workload

CogVideoX-2B is a practical public text-to-video candidate for a single A100
feasibility run. Its model card describes the 2B checkpoint as Apache-2.0 and
recommends FP16 for that model. The Diffusers guide uses 49 frames and 50
inference steps. Upstream's reported A100 memory and speed figures are planning
references, not measurements from this project: [CogVideoX-2B model card](https://huggingface.co/zai-org/CogVideoX-2b),
[Diffusers CogVideoX guide](https://huggingface.co/docs/diffusers/v0.37.1/using-diffusers/cogvideox).

The experiment runner requires a local pinned model directory. The tested
research environment used Diffusers 0.37.1, Accelerate 1.16.0, Transformers
4.57.6, Hugging Face Hub 0.36.2, SentencePiece 0.2.3 and imageio-ffmpeg
alongside the host's PyTorch 2.7.0/CUDA 12.8. SentencePiece is required by the
model's T5 tokenizer. Reuse a compatible system CUDA PyTorch when present;
avoid resolving a second CUDA stack just to install the Python pipeline.

```bash
python experiments/research/run_video_generation.py \
  --model-dir /path/to/local/CogVideoX-2B \
  --model zai-org/CogVideoX-2b \
  --model-revision 1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01 \
  --device cuda:0 --steps 50 --frames 49 --seed 42 \
  --budget-authorization APPROVED_SCOPE_REFERENCE \
  --output-root /persistent/research-runs
```

The runner records pipeline load, CUDA initialization, model transfer with an
explicit completion synchronization, diffusion generation with a completion
sync, video encoding, GPU peak allocation and checksums for local model files
and the generated MP4. It does not claim hardware-level attribution. One
successful video is a feasibility observation, not a repeated performance or
diagnostic-accuracy cohort. Page-cache state remains unknown.

## Repeated A100 observations

Three additional repetitions of the same 49-frame, 50-step, seed-42 workload
completed on the pinned revision. All three manifest schemas and
manifest-referenced artifact checksums validated. Each produced the same
419,799-byte MP4 digest
`5193ec2d0012a0aa979f54d6433d829538688ac7d34e3b3892141a0645d61d80`.
Across n=3, generation wall time median/MAD/range was 84.851/0.121/
84.665–84.972 s; its CUDA-event interval was 84.850/0.121/84.665–84.971 s.
Peak allocated GPU memory was 19,783,726,080–19,784,375,808 bytes. Model-ready
time was 46.612/17.584/29.028–110.642 s; host-to-device wall time was
22.019/14.790/7.229–81.717 s, and the CUDA-event interval was
21.872/14.799/7.073–81.568 s. The large readiness/transfer ranges are retained;
attached model cache state is unknown, so they do not establish a storage or
PCIe cause.

Per-run model-file SHA-256 inventory over the 13.8 GB attached model tree
added substantial post-generation finalization time on virtiofs. Total runner
durations were 299.010, 150.507 and 132.893 s. This is observed validation
overhead and was not measured with an uninstrumented paired control. All raw
runs and MP4 files are preserved under the persistent directory
`runs/cogvideox-2b-repeated/`.
