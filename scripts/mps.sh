#!/bin/bash
# NVIDIA MPS lets several small fine-tuning processes use the GPU at the same time
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
pgrep -x nvidia-cuda-mps > /dev/null || nvidia-cuda-mps-control -d
