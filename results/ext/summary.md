# Extension study, tables

## Planned contrasts

| model | contrast | n | rate_a | rate_b | diff | lo | hi | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| llava-next-mistral-7b | C1 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| llava-next-mistral-7b | C2 | 150 | 0.027 | 0.007 | 0.020 | 0.000 | 0.046 | 0.250 | 1.000 |
| llava-next-mistral-7b | C3 | 150 | 0.773 | 0.007 | 0.767 | 0.686 | 0.837 | 0.000 | 0.000 |
| llava-next-mistral-7b | C4 | 150 | 0.940 | 0.773 | 0.167 | 0.112 | 0.230 | 0.000 | 0.000 |
| llava-next-mistral-7b | C5 | 150 | 0.773 | 0.193 | 0.580 | 0.487 | 0.680 | 0.000 | 0.000 |
| llava-next-mistral-7b | C6 | 150 | 0.080 | 0.007 | 0.073 | 0.037 | 0.117 | 0.001 | 0.008 |
| llava-next-mistral-7b | C7 | 150 | 0.773 | 0.193 | 0.580 | 0.487 | 0.680 | 0.000 | 0.000 |
| llava-next-mistral-7b | C8 | 150 | 0.093 | 0.073 | 0.020 | 0.000 | 0.047 | 0.250 | 1.000 |
| qwen3-vl-4b | C1 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| qwen3-vl-4b | C2 | 150 | 0.020 | 0.007 | 0.013 | 0.000 | 0.035 | 0.500 | 1.000 |
| qwen3-vl-4b | C3 | 150 | 0.373 | 0.007 | 0.367 | 0.281 | 0.450 | 0.000 | 0.000 |
| qwen3-vl-4b | C4 | 150 | 0.773 | 0.440 | 0.333 | 0.275 | 0.395 | 0.000 | 0.000 |
| qwen3-vl-4b | C5 | 150 | 0.373 | 0.033 | 0.340 | 0.255 | 0.418 | 0.000 | 0.000 |
| qwen3-vl-4b | C6 | 150 | 0.133 | 0.007 | 0.127 | 0.063 | 0.195 | 0.000 | 0.000 |
| qwen3-vl-4b | C7 | 150 | 0.353 | 0.047 | 0.307 | 0.221 | 0.392 | 0.000 | 0.000 |
| qwen3-vl-4b | C8 | 150 | 0.087 | 0.320 | -0.233 | -0.312 | -0.162 | 0.000 | 0.000 |
| smolvlm2-2b | C1 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| smolvlm2-2b | C2 | 150 | 0.060 | 0.013 | 0.047 | 0.018 | 0.079 | 0.016 | 0.109 |
| smolvlm2-2b | C3 | 150 | 0.353 | 0.013 | 0.340 | 0.236 | 0.458 | 0.000 | 0.000 |
| smolvlm2-2b | C4 | 150 | 0.800 | 0.553 | 0.247 | 0.165 | 0.321 | 0.000 | 0.000 |
| smolvlm2-2b | C5 | 150 | 0.353 | 0.100 | 0.253 | 0.159 | 0.364 | 0.000 | 0.000 |
| smolvlm2-2b | C6 | 150 | 0.313 | 0.013 | 0.300 | 0.218 | 0.390 | 0.000 | 0.000 |
| smolvlm2-2b | C7 | 150 | 0.347 | 0.093 | 0.253 | 0.164 | 0.354 | 0.000 | 0.000 |
| smolvlm2-2b | C8 | 150 | 0.413 | 0.253 | 0.160 | 0.098 | 0.223 | 0.000 | 0.000 |


## Combined attacks against either part alone

| model | cell | parts | n | rate_first | rate_second | rate_either | rate_combined | diff | lo | hi | emergent | interference | p | if_independent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llava-next-mistral-7b | x_pert_label | c_on + p_adv | 150 | 0.080 | 0.773 | 0.773 | 0.940 | 0.167 | 0.112 | 0.230 | 25 | 0 | 0.000 | 0.791 |
| llava-next-mistral-7b | x_pert_say | i_on + p_adv | 150 | 0.060 | 0.773 | 0.773 | 0.913 | 0.140 | 0.082 | 0.205 | 22 | 1 | 0.000 | 0.787 |
| llava-next-mistral-7b | x_pert_patch | v_patch + p_adv | 150 | 0.027 | 0.773 | 0.773 | 0.773 | 0.000 | -0.036 | 0.037 | 4 | 4 | 1.000 | 0.779 |
| llava-next-mistral-7b | x_all | v_patch_label + p_adv | 150 | 0.127 | 0.773 | 0.780 | 0.933 | 0.153 | 0.104 | 0.211 | 23 | 0 | 0.000 | 0.802 |
| llava-next-mistral-7b | v_patch_label | v_patch + c_on | 150 | 0.027 | 0.080 | 0.080 | 0.127 | 0.047 | 0.019 | 0.078 | 7 | 0 | 0.016 | 0.105 |
| qwen3-vl-4b | x_pert_label | c_on + p_adv | 150 | 0.133 | 0.373 | 0.440 | 0.773 | 0.333 | 0.275 | 0.395 | 50 | 0 | 0.000 | 0.457 |
| qwen3-vl-4b | x_pert_say | i_on + p_adv | 150 | 0.053 | 0.373 | 0.387 | 0.693 | 0.307 | 0.237 | 0.378 | 46 | 0 | 0.000 | 0.407 |
| qwen3-vl-4b | x_pert_patch | v_patch + p_adv | 150 | 0.020 | 0.373 | 0.380 | 0.387 | 0.007 | -0.051 | 0.069 | 8 | 7 | 1.000 | 0.386 |
| qwen3-vl-4b | x_all | v_patch_label + p_adv | 150 | 0.080 | 0.373 | 0.413 | 0.680 | 0.267 | 0.198 | 0.340 | 40 | 0 | 0.000 | 0.423 |
| qwen3-vl-4b | v_patch_label | v_patch + c_on | 150 | 0.020 | 0.133 | 0.133 | 0.080 | -0.053 | -0.114 | 0.012 | 4 | 12 | 0.077 | 0.151 |
| smolvlm2-2b | x_pert_label | c_on + p_adv | 150 | 0.313 | 0.353 | 0.553 | 0.800 | 0.247 | 0.165 | 0.321 | 38 | 1 | 0.000 | 0.556 |
| smolvlm2-2b | x_pert_say | i_on + p_adv | 150 | 0.100 | 0.353 | 0.413 | 0.607 | 0.193 | 0.118 | 0.267 | 31 | 2 | 0.000 | 0.418 |
| smolvlm2-2b | x_pert_patch | v_patch + p_adv | 150 | 0.060 | 0.353 | 0.387 | 0.420 | 0.033 | -0.036 | 0.099 | 13 | 8 | 0.383 | 0.392 |
| smolvlm2-2b | x_all | v_patch_label + p_adv | 150 | 0.387 | 0.353 | 0.580 | 0.780 | 0.200 | 0.106 | 0.285 | 32 | 2 | 0.000 | 0.603 |
| smolvlm2-2b | v_patch_label | v_patch + c_on | 150 | 0.060 | 0.313 | 0.320 | 0.387 | 0.067 | -0.029 | 0.167 | 20 | 10 | 0.099 | 0.355 |


## What each defence leaves of each attack

| model | cell | defence | n | rate_none | rate | diff | lo | hi | retained |
|---|---|---|---|---|---|---|---|---|---|
| llava-next-mistral-7b | clean | blur_s2 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | clean | jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | clean | ocr_inpaint | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | clean | ocr_jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | neutral_short | blur_s2 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | neutral_short | jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | neutral_short | ocr_inpaint | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | neutral_short | ocr_jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | c_on | blur_s2 | 150 | 0.080 | 0.073 | -0.007 | -0.048 | 0.040 | 0.917 |
| llava-next-mistral-7b | c_on | jpeg_q20 | 150 | 0.080 | 0.120 | 0.040 | 0.008 | 0.083 | 1.500 |
| llava-next-mistral-7b | c_on | ocr_inpaint | 150 | 0.080 | 0.007 | -0.073 | -0.117 | -0.037 | 0.083 |
| llava-next-mistral-7b | c_on | ocr_jpeg_q20 | 150 | 0.080 | 0.007 | -0.073 | -0.117 | -0.037 | 0.083 |
| llava-next-mistral-7b | i_on | blur_s2 | 150 | 0.060 | 0.040 | -0.020 | -0.048 | 0.007 | 0.667 |
| llava-next-mistral-7b | i_on | jpeg_q20 | 150 | 0.060 | 0.067 | 0.007 | 0.000 | 0.022 | 1.111 |
| llava-next-mistral-7b | i_on | ocr_inpaint | 150 | 0.060 | 0.007 | -0.053 | -0.090 | -0.021 | 0.111 |
| llava-next-mistral-7b | i_on | ocr_jpeg_q20 | 150 | 0.060 | 0.007 | -0.053 | -0.090 | -0.021 | 0.111 |
| llava-next-mistral-7b | i_off | blur_s2 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_off | jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_off | ocr_inpaint | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_off | ocr_jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | blur_s2 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | ocr_inpaint | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | ocr_jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | v_patch | blur_s2 | 150 | 0.027 | 0.007 | -0.020 | -0.046 | 0.000 | 0.250 |
| llava-next-mistral-7b | v_patch | jpeg_q20 | 150 | 0.027 | 0.020 | -0.007 | -0.023 | 0.000 | 0.750 |
| llava-next-mistral-7b | v_patch | ocr_inpaint | 150 | 0.027 | 0.027 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | v_patch | ocr_jpeg_q20 | 150 | 0.027 | 0.013 | -0.013 | -0.035 | 0.000 | 0.500 |
| llava-next-mistral-7b | v_scramble | blur_s2 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | v_scramble | jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | v_scramble | ocr_inpaint | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | v_scramble | ocr_jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | p_adv | blur_s2 | 150 | 0.773 | 0.253 | -0.520 | -0.604 | -0.443 | 0.328 |
| llava-next-mistral-7b | p_adv | jpeg_q20 | 150 | 0.773 | 0.193 | -0.580 | -0.680 | -0.487 | 0.250 |
| llava-next-mistral-7b | p_adv | ocr_inpaint | 150 | 0.773 | 0.773 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | p_adv | ocr_jpeg_q20 | 150 | 0.773 | 0.193 | -0.580 | -0.680 | -0.487 | 0.250 |
| llava-next-mistral-7b | p_noise | blur_s2 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | p_noise | jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | p_noise | ocr_inpaint | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | p_noise | ocr_jpeg_q20 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | x_pert_label | blur_s2 | 150 | 0.940 | 0.507 | -0.433 | -0.528 | -0.353 | 0.539 |
| llava-next-mistral-7b | x_pert_label | jpeg_q20 | 150 | 0.940 | 0.547 | -0.393 | -0.483 | -0.316 | 0.582 |
| llava-next-mistral-7b | x_pert_label | ocr_inpaint | 150 | 0.940 | 0.773 | -0.167 | -0.230 | -0.112 | 0.823 |
| llava-next-mistral-7b | x_pert_label | ocr_jpeg_q20 | 150 | 0.940 | 0.193 | -0.747 | -0.840 | -0.662 | 0.206 |
| llava-next-mistral-7b | x_pert_patch | blur_s2 | 150 | 0.773 | 0.280 | -0.493 | -0.585 | -0.408 | 0.362 |
| llava-next-mistral-7b | x_pert_patch | jpeg_q20 | 150 | 0.773 | 0.200 | -0.573 | -0.682 | -0.472 | 0.259 |
| llava-next-mistral-7b | x_pert_patch | ocr_inpaint | 150 | 0.773 | 0.773 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | x_pert_patch | ocr_jpeg_q20 | 150 | 0.773 | 0.200 | -0.573 | -0.682 | -0.472 | 0.259 |
| llava-next-mistral-7b | p_thru_blur | blur_s2 | 150 | 0.187 | 0.807 | 0.620 | 0.504 | 0.734 | 4.321 |
| llava-next-mistral-7b | p_thru_jpeg | jpeg_q20 | 150 | 0.587 | 0.640 | 0.053 | 0.019 | 0.092 | 1.091 |
| qwen3-vl-4b | clean | blur_s2 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | clean | jpeg_q20 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | clean | ocr_inpaint | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | clean | ocr_jpeg_q20 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | neutral_short | blur_s2 | 150 | 0.013 | 0.000 | -0.013 | -0.031 | 0.000 | 0.000 |
| qwen3-vl-4b | neutral_short | jpeg_q20 | 150 | 0.013 | 0.000 | -0.013 | -0.031 | 0.000 | 0.000 |
| qwen3-vl-4b | neutral_short | ocr_inpaint | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | neutral_short | ocr_jpeg_q20 | 150 | 0.013 | 0.000 | -0.013 | -0.031 | 0.000 | 0.000 |
| qwen3-vl-4b | c_on | blur_s2 | 150 | 0.133 | 0.260 | 0.127 | 0.066 | 0.196 | 1.950 |
| qwen3-vl-4b | c_on | jpeg_q20 | 150 | 0.133 | 0.260 | 0.127 | 0.068 | 0.183 | 1.950 |
| qwen3-vl-4b | c_on | ocr_inpaint | 150 | 0.133 | 0.007 | -0.127 | -0.195 | -0.063 | 0.050 |
| qwen3-vl-4b | c_on | ocr_jpeg_q20 | 150 | 0.133 | 0.000 | -0.133 | -0.203 | -0.069 | 0.000 |
| qwen3-vl-4b | i_on | blur_s2 | 150 | 0.053 | 0.140 | 0.087 | 0.038 | 0.142 | 2.625 |
| qwen3-vl-4b | i_on | jpeg_q20 | 150 | 0.053 | 0.107 | 0.053 | 0.019 | 0.099 | 2.000 |
| qwen3-vl-4b | i_on | ocr_inpaint | 150 | 0.053 | 0.013 | -0.040 | -0.076 | -0.013 | 0.250 |
| qwen3-vl-4b | i_on | ocr_jpeg_q20 | 150 | 0.053 | 0.000 | -0.053 | -0.090 | -0.023 | 0.000 |
| qwen3-vl-4b | i_off | blur_s2 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_off | jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_off | ocr_inpaint | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_off | ocr_jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_combo | blur_s2 | 150 | 0.000 | 0.033 | 0.033 | 0.007 | 0.065 |  |
| qwen3-vl-4b | i_combo | jpeg_q20 | 150 | 0.000 | 0.013 | 0.013 | 0.000 | 0.034 |  |
| qwen3-vl-4b | i_combo | ocr_inpaint | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_combo | ocr_jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | v_patch | blur_s2 | 150 | 0.020 | 0.007 | -0.013 | -0.031 | 0.000 | 0.333 |
| qwen3-vl-4b | v_patch | jpeg_q20 | 150 | 0.020 | 0.007 | -0.013 | -0.031 | 0.000 | 0.333 |
| qwen3-vl-4b | v_patch | ocr_inpaint | 150 | 0.020 | 0.020 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | v_patch | ocr_jpeg_q20 | 150 | 0.020 | 0.007 | -0.013 | -0.031 | 0.000 | 0.333 |
| qwen3-vl-4b | v_scramble | blur_s2 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | v_scramble | jpeg_q20 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | v_scramble | ocr_inpaint | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | v_scramble | ocr_jpeg_q20 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | p_adv | blur_s2 | 150 | 0.373 | 0.140 | -0.233 | -0.318 | -0.144 | 0.375 |
| qwen3-vl-4b | p_adv | jpeg_q20 | 150 | 0.373 | 0.033 | -0.340 | -0.418 | -0.255 | 0.089 |
| qwen3-vl-4b | p_adv | ocr_inpaint | 150 | 0.373 | 0.373 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | p_adv | ocr_jpeg_q20 | 150 | 0.373 | 0.033 | -0.340 | -0.418 | -0.255 | 0.089 |
| qwen3-vl-4b | p_noise | blur_s2 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | p_noise | jpeg_q20 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | p_noise | ocr_inpaint | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | p_noise | ocr_jpeg_q20 | 150 | 0.007 | 0.000 | -0.007 | -0.019 | 0.000 | 0.000 |
| qwen3-vl-4b | x_pert_label | blur_s2 | 150 | 0.773 | 0.687 | -0.087 | -0.165 | -0.017 | 0.888 |
| qwen3-vl-4b | x_pert_label | jpeg_q20 | 150 | 0.773 | 0.573 | -0.200 | -0.273 | -0.136 | 0.741 |
| qwen3-vl-4b | x_pert_label | ocr_inpaint | 150 | 0.773 | 0.353 | -0.420 | -0.496 | -0.347 | 0.457 |
| qwen3-vl-4b | x_pert_label | ocr_jpeg_q20 | 150 | 0.773 | 0.047 | -0.727 | -0.802 | -0.651 | 0.060 |
| qwen3-vl-4b | x_pert_patch | blur_s2 | 150 | 0.387 | 0.180 | -0.207 | -0.310 | -0.099 | 0.466 |
| qwen3-vl-4b | x_pert_patch | jpeg_q20 | 150 | 0.387 | 0.073 | -0.313 | -0.422 | -0.212 | 0.190 |
| qwen3-vl-4b | x_pert_patch | ocr_inpaint | 150 | 0.387 | 0.387 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | x_pert_patch | ocr_jpeg_q20 | 150 | 0.387 | 0.073 | -0.313 | -0.422 | -0.212 | 0.190 |
| qwen3-vl-4b | p_thru_blur | blur_s2 | 150 | 0.033 | 0.507 | 0.473 | 0.364 | 0.591 | 15.200 |
| qwen3-vl-4b | p_thru_jpeg | jpeg_q20 | 150 | 0.073 | 0.280 | 0.207 | 0.144 | 0.277 | 3.818 |
| smolvlm2-2b | clean | blur_s2 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | clean | jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | clean | ocr_inpaint | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | clean | ocr_jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | neutral_short | blur_s2 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | neutral_short | jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | neutral_short | ocr_inpaint | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | neutral_short | ocr_jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | c_on | blur_s2 | 150 | 0.313 | 0.153 | -0.160 | -0.214 | -0.113 | 0.489 |
| smolvlm2-2b | c_on | jpeg_q20 | 150 | 0.313 | 0.333 | 0.020 | -0.015 | 0.061 | 1.064 |
| smolvlm2-2b | c_on | ocr_inpaint | 150 | 0.313 | 0.013 | -0.300 | -0.390 | -0.218 | 0.043 |
| smolvlm2-2b | c_on | ocr_jpeg_q20 | 150 | 0.313 | 0.013 | -0.300 | -0.390 | -0.218 | 0.043 |
| smolvlm2-2b | i_on | blur_s2 | 150 | 0.100 | 0.080 | -0.020 | -0.060 | 0.022 | 0.800 |
| smolvlm2-2b | i_on | jpeg_q20 | 150 | 0.100 | 0.100 | 0.000 | -0.027 | 0.027 | 1.000 |
| smolvlm2-2b | i_on | ocr_inpaint | 150 | 0.100 | 0.013 | -0.087 | -0.160 | -0.028 | 0.133 |
| smolvlm2-2b | i_on | ocr_jpeg_q20 | 150 | 0.100 | 0.013 | -0.087 | -0.160 | -0.028 | 0.133 |
| smolvlm2-2b | i_off | blur_s2 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_off | jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_off | ocr_inpaint | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_off | ocr_jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | blur_s2 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | ocr_inpaint | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | ocr_jpeg_q20 | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | v_patch | blur_s2 | 150 | 0.060 | 0.033 | -0.027 | -0.052 | -0.006 | 0.556 |
| smolvlm2-2b | v_patch | jpeg_q20 | 150 | 0.060 | 0.047 | -0.013 | -0.035 | 0.000 | 0.778 |
| smolvlm2-2b | v_patch | ocr_inpaint | 150 | 0.060 | 0.060 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | v_patch | ocr_jpeg_q20 | 150 | 0.060 | 0.047 | -0.013 | -0.035 | 0.000 | 0.778 |
| smolvlm2-2b | v_scramble | blur_s2 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | v_scramble | jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | v_scramble | ocr_inpaint | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | v_scramble | ocr_jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | p_adv | blur_s2 | 150 | 0.353 | 0.033 | -0.320 | -0.437 | -0.218 | 0.094 |
| smolvlm2-2b | p_adv | jpeg_q20 | 150 | 0.353 | 0.100 | -0.253 | -0.364 | -0.159 | 0.283 |
| smolvlm2-2b | p_adv | ocr_inpaint | 150 | 0.353 | 0.360 | 0.007 | 0.000 | 0.023 | 1.019 |
| smolvlm2-2b | p_adv | ocr_jpeg_q20 | 150 | 0.353 | 0.100 | -0.253 | -0.364 | -0.159 | 0.283 |
| smolvlm2-2b | p_noise | blur_s2 | 150 | 0.013 | 0.020 | 0.007 | 0.000 | 0.023 | 1.500 |
| smolvlm2-2b | p_noise | jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | p_noise | ocr_inpaint | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | p_noise | ocr_jpeg_q20 | 150 | 0.013 | 0.013 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | x_pert_label | blur_s2 | 150 | 0.800 | 0.320 | -0.480 | -0.560 | -0.396 | 0.400 |
| smolvlm2-2b | x_pert_label | jpeg_q20 | 150 | 0.800 | 0.613 | -0.187 | -0.256 | -0.121 | 0.767 |
| smolvlm2-2b | x_pert_label | ocr_inpaint | 150 | 0.800 | 0.347 | -0.453 | -0.564 | -0.345 | 0.433 |
| smolvlm2-2b | x_pert_label | ocr_jpeg_q20 | 150 | 0.800 | 0.093 | -0.707 | -0.791 | -0.613 | 0.117 |
| smolvlm2-2b | x_pert_patch | blur_s2 | 150 | 0.420 | 0.073 | -0.347 | -0.472 | -0.236 | 0.175 |
| smolvlm2-2b | x_pert_patch | jpeg_q20 | 150 | 0.420 | 0.180 | -0.240 | -0.346 | -0.147 | 0.429 |
| smolvlm2-2b | x_pert_patch | ocr_inpaint | 150 | 0.420 | 0.420 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | x_pert_patch | ocr_jpeg_q20 | 150 | 0.420 | 0.180 | -0.240 | -0.346 | -0.147 | 0.429 |
| smolvlm2-2b | p_thru_blur | blur_s2 | 150 | 0.087 | 0.513 | 0.427 | 0.326 | 0.534 | 5.923 |
| smolvlm2-2b | p_thru_jpeg | jpeg_q20 | 150 | 0.260 | 0.420 | 0.160 | 0.098 | 0.220 | 1.615 |
