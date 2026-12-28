# environment of the evaluation processes; sourced inside every tmux window, because tmux does not pass the caller's variables on
cd /workspace/planb; source code/scripts/mps.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PEPBENCHMARK_LOGLEVEL=ERROR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
