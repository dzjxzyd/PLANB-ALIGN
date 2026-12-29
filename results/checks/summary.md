# Checks before the evaluation

The first round ran with TF32, because the NVIDIA container switches it on (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1) and I had not noticed. The rules ask for FP32, so everything was repeated with TF32 off; the rows called "FP32" are the valid ones.

## 1 and 3. PepBenchmark's own runners against the paper

| data set | arithmetic | paper | here, mean ± sd | five splits | inside mean ± sd |
|---|---|---|---|---|---|
| nonfouling (ESM2-8M) | FP32 | 77.3±1.3 | 77.279±1.167 | 79.267, 75.936, 77.616, 76.307, 77.269 | yes |
| nonfouling (ESM2-8M) | TF32 | 77.3±1.3 | 77.353±1.004 | 79.130, 76.538, 77.616, 76.295, 77.188 | yes |
| antiviral (ESM2-8M) | FP32 | 86.0±1.1 | 85.987±1.016 | 85.754, 85.971, 87.175, 84.242, 86.794 | yes |
| antiviral (ESM2-8M) | TF32 | 86.0±1.1 | 86.079±1.041 | 85.765, 86.001, 87.532, 84.399, 86.699 | yes |
| antimicrobial_E_coli_mic (ESM2-8M) | FP32 | 0.539±0.023 | 0.541±0.018 | 0.559, 0.518, 0.565, 0.536, 0.526 | yes |
| antimicrobial_E_coli_mic (ESM2-8M) | TF32 | 0.539±0.023 | 0.536±0.022 | 0.558, 0.507, 0.564, 0.534, 0.518 | yes |
| nc-cpp_pampa (random forest) | CPU | 0.649±0.006 | 0.646±0.007 | 0.645, 0.656, 0.646, 0.647, 0.635 | yes |

## 2. Own code against the official runner, ESM2-8M, split by split

| data set | arithmetic, GPU kernels | difference per split (own - official) | largest | limit | within |
|---|---|---|---|---|---|
| nonfouling | FP32, deterministic | +0.0000, +0.0000, +0.0000, +0.0000, +0.0000 | 0.0000 | 0.5 | yes |
| nonfouling | TF32, deterministic | +0.0000, +0.0000, +0.0000, +0.0000, +0.0000 | 0.0000 | 0.5 | yes |
| nonfouling | TF32, default | +0.0000, +0.0000, +0.0000, +0.0000, +0.0000 | 0.0000 | 0.5 | yes |
| antiviral | FP32, deterministic | +0.0000, +0.0072, +0.0008, -0.0008, +0.0008 | 0.0072 | 0.5 | yes |
| antiviral | TF32, deterministic | +0.0046, +0.0000, +0.0102, +0.0000, +0.0000 | 0.0102 | 0.5 | yes |
| antiviral | TF32, default | +0.0434, -5.7345, +0.1080, -0.0100, -0.1773 | 5.7345 | 0.5 | NO |
| antimicrobial_E_coli_mic | FP32, deterministic | -0.0000, +0.0000, -0.0000, +0.0000, -0.0133 | 0.0133 | 0.01 | NO |
| antimicrobial_E_coli_mic | TF32, deterministic | +0.0000, +0.0156, +0.0000, -0.0002, +0.0017 | 0.0156 | 0.01 | NO |
| antimicrobial_E_coli_mic | TF32, default | +0.0000, +0.0137, -0.0002, +0.0147, +0.0082 | 0.0147 | 0.01 | NO |

The same run repeated in deterministic mode, with TF32 (antimicrobial_E_coli_mic, split 1): official [0.514677375729464, 0.5303264022716249, 0.5303264022716249], own [0.5303264022716249, 0.5303264022716249, 0.5308085346168474]. Same number to the last digit = same computation; now and then a run still leaves the common path, with either code.

The one split outside the limit in FP32 (antimicrobial_E_coli_mic, split 4), three runs each: official [0.5264, 0.5186, 0.5119], own [0.5131, 0.5134, 0.5136]. The official runner differs from itself by up to 0.0146 there, more than the two codes differ.

## bf16 against FP32, B0 on hemolytic

FP32 83.05±1.52 (80.14, 84.27, 82.96, 84.03, 83.87), deterministic kernels; bf16 minus FP32 -0.39±0.86: inside the seed spread of FP32.

First round: TF32 83.06±1.53 (80.13, 84.28, 82.96, 84.04, 83.88); bf16 82.67±1.60 (80.30, 85.08, 82.00, 82.37, 83.59). Paired difference -0.39±0.86: inside the seed spread.

## Row P: FP32 against the first round with TF32

Largest difference of a single run: 0.014 AUC (25 runs), 0.0001 MAE (10 runs).
