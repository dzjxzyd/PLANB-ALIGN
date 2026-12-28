# environment of the evaluation processes; sourced inside every tmux window, because tmux does not pass the caller's variables on
cd /workspace/planb; source code/scripts/mps.sh
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE  # the NVIDIA container switches TF32 on, so that FP32 would silently be reduced precision
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PEPBENCHMARK_LOGLEVEL=ERROR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
