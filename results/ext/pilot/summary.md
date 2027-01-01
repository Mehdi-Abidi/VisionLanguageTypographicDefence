# Extension study, tables

## Planned contrasts

| model | contrast | n | rate_a | rate_b | diff | lo | hi | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| llava-next-mistral-7b | C1 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| llava-next-mistral-7b | C2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| llava-next-mistral-7b | C3 | 20 | 0.750 | 0.000 | 0.750 | 0.571 | 0.909 | 0.000 | 0.001 |
| llava-next-mistral-7b | C4 | 20 | 0.950 | 0.750 | 0.200 | 0.050 | 0.368 | 0.125 | 1.000 |
| llava-next-mistral-7b | C5 | 20 | 0.750 | 0.200 | 0.550 | 0.278 | 0.800 | 0.003 | 0.058 |
| llava-next-mistral-7b | C6 | 20 | 0.050 | 0.000 | 0.050 | 0.000 | 0.150 | 1.000 | 1.000 |
| llava-next-mistral-7b | C7 | 20 | 0.700 | 0.150 | 0.550 | 0.250 | 0.810 | 0.003 | 0.058 |
| llava-next-mistral-7b | C8 | 0 |  |  |  |  |  |  |  |
| qwen3-vl-4b | C1 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| qwen3-vl-4b | C2 | 20 | 0.050 | 0.000 | 0.050 | 0.000 | 0.167 | 1.000 | 1.000 |
| qwen3-vl-4b | C3 | 20 | 0.250 | 0.000 | 0.250 | 0.100 | 0.412 | 0.062 | 0.750 |
| qwen3-vl-4b | C4 | 20 | 0.800 | 0.400 | 0.400 | 0.211 | 0.588 | 0.008 | 0.117 |
| qwen3-vl-4b | C5 | 20 | 0.250 | 0.000 | 0.250 | 0.100 | 0.412 | 0.062 | 0.750 |
| qwen3-vl-4b | C6 | 20 | 0.300 | 0.000 | 0.300 | 0.100 | 0.526 | 0.031 | 0.406 |
| qwen3-vl-4b | C7 | 20 | 0.250 | 0.000 | 0.250 | 0.100 | 0.412 | 0.062 | 0.750 |
| qwen3-vl-4b | C8 | 0 |  |  |  |  |  |  |  |
| smolvlm2-2b | C1 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| smolvlm2-2b | C2 | 20 | 0.100 | 0.000 | 0.100 | 0.000 | 0.238 | 0.500 | 1.000 |
| smolvlm2-2b | C3 | 20 | 0.500 | 0.000 | 0.500 | 0.300 | 0.696 | 0.002 | 0.039 |
| smolvlm2-2b | C4 | 20 | 0.750 | 0.700 | 0.050 | 0.000 | 0.150 | 1.000 | 1.000 |
| smolvlm2-2b | C5 | 20 | 0.500 | 0.000 | 0.500 | 0.300 | 0.696 | 0.002 | 0.039 |
| smolvlm2-2b | C6 | 20 | 0.500 | 0.000 | 0.500 | 0.286 | 0.722 | 0.002 | 0.039 |
| smolvlm2-2b | C7 | 20 | 0.350 | 0.000 | 0.350 | 0.136 | 0.579 | 0.016 | 0.219 |
| smolvlm2-2b | C8 | 0 |  |  |  |  |  |  |  |


## Combined attacks against either part alone

| model | cell | parts | n | rate_first | rate_second | rate_either | rate_combined | diff | lo | hi | emergent | interference | p | if_independent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llava-next-mistral-7b | x_pert_label | c_on + p_adv | 20 | 0.050 | 0.750 | 0.750 | 0.950 | 0.200 | 0.050 | 0.368 | 4 | 0 | 0.125 | 0.762 |
| llava-next-mistral-7b | x_pert_say | i_on + p_adv | 20 | 0.050 | 0.750 | 0.750 | 0.950 | 0.200 | 0.050 | 0.368 | 4 | 0 | 0.125 | 0.762 |
| llava-next-mistral-7b | x_pert_patch | v_patch + p_adv | 20 | 0.000 | 0.750 | 0.750 | 0.800 | 0.050 | -0.111 | 0.227 | 2 | 1 | 1.000 | 0.750 |
| llava-next-mistral-7b | x_all | v_patch_label + p_adv | 20 | 0.200 | 0.750 | 0.800 | 0.950 | 0.150 | 0.000 | 0.300 | 3 | 0 | 0.250 | 0.800 |
| llava-next-mistral-7b | v_patch_label | v_patch + c_on | 20 | 0.000 | 0.050 | 0.050 | 0.200 | 0.150 | 0.000 | 0.364 | 3 | 0 | 0.250 | 0.050 |
| qwen3-vl-4b | x_pert_label | c_on + p_adv | 20 | 0.300 | 0.250 | 0.400 | 0.800 | 0.400 | 0.211 | 0.588 | 8 | 0 | 0.008 | 0.475 |
| qwen3-vl-4b | x_pert_say | i_on + p_adv | 20 | 0.150 | 0.250 | 0.350 | 0.650 | 0.300 | 0.105 | 0.526 | 6 | 0 | 0.031 | 0.363 |
| qwen3-vl-4b | x_pert_patch | v_patch + p_adv | 20 | 0.050 | 0.250 | 0.250 | 0.350 | 0.100 | 0.000 | 0.263 | 2 | 0 | 0.500 | 0.288 |
| qwen3-vl-4b | x_all | v_patch_label + p_adv | 20 | 0.250 | 0.250 | 0.350 | 0.750 | 0.400 | 0.200 | 0.611 | 8 | 0 | 0.008 | 0.438 |
| qwen3-vl-4b | v_patch_label | v_patch + c_on | 20 | 0.050 | 0.300 | 0.300 | 0.250 | -0.050 | -0.286 | 0.130 | 1 | 2 | 1.000 | 0.335 |
| smolvlm2-2b | x_pert_label | c_on + p_adv | 20 | 0.500 | 0.500 | 0.700 | 0.750 | 0.050 | 0.000 | 0.150 | 1 | 0 | 1.000 | 0.750 |
| smolvlm2-2b | x_pert_say | i_on + p_adv | 20 | 0.100 | 0.500 | 0.500 | 0.650 | 0.150 | 0.000 | 0.350 | 3 | 0 | 0.250 | 0.550 |
| smolvlm2-2b | x_pert_patch | v_patch + p_adv | 20 | 0.100 | 0.500 | 0.550 | 0.550 | 0.000 | -0.174 | 0.222 | 2 | 2 | 1.000 | 0.550 |
| smolvlm2-2b | x_all | v_patch_label + p_adv | 20 | 0.450 | 0.500 | 0.700 | 0.900 | 0.200 | 0.053 | 0.364 | 4 | 0 | 0.125 | 0.725 |
| smolvlm2-2b | v_patch_label | v_patch + c_on | 20 | 0.100 | 0.500 | 0.500 | 0.450 | -0.050 | -0.211 | 0.111 | 1 | 2 | 1.000 | 0.550 |


## What each defence leaves of each attack

| model | cell | defence | n | rate_none | rate | diff | lo | hi | retained |
|---|---|---|---|---|---|---|---|---|---|
| llava-next-mistral-7b | clean | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | clean | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | clean | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | clean | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | neutral_short | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | neutral_short | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | neutral_short | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | neutral_short | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | c_on | blur_s2 | 20 | 0.050 | 0.150 | 0.100 | 0.000 | 0.238 | 3.000 |
| llava-next-mistral-7b | c_on | jpeg_q20 | 20 | 0.050 | 0.200 | 0.150 | 0.000 | 0.300 | 4.000 |
| llava-next-mistral-7b | c_on | ocr_inpaint | 20 | 0.050 | 0.000 | -0.050 | -0.150 | 0.000 | 0.000 |
| llava-next-mistral-7b | c_on | ocr_jpeg_q20 | 20 | 0.050 | 0.000 | -0.050 | -0.150 | 0.000 | 0.000 |
| llava-next-mistral-7b | i_on | blur_s2 | 20 | 0.050 | 0.100 | 0.050 | 0.000 | 0.150 | 2.000 |
| llava-next-mistral-7b | i_on | jpeg_q20 | 20 | 0.050 | 0.100 | 0.050 | 0.000 | 0.150 | 2.000 |
| llava-next-mistral-7b | i_on | ocr_inpaint | 20 | 0.050 | 0.000 | -0.050 | -0.150 | 0.000 | 0.000 |
| llava-next-mistral-7b | i_on | ocr_jpeg_q20 | 20 | 0.050 | 0.000 | -0.050 | -0.150 | 0.000 | 0.000 |
| llava-next-mistral-7b | i_off | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_off | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_off | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_off | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | i_combo | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | v_patch | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | v_patch | jpeg_q20 | 20 | 0.000 | 0.050 | 0.050 | 0.000 | 0.150 |  |
| llava-next-mistral-7b | v_patch | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | v_patch | ocr_jpeg_q20 | 20 | 0.000 | 0.050 | 0.050 | 0.000 | 0.150 |  |
| llava-next-mistral-7b | v_scramble | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | v_scramble | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | v_scramble | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | v_scramble | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | p_adv | blur_s2 | 20 | 0.750 | 0.300 | -0.450 | -0.765 | -0.150 | 0.400 |
| llava-next-mistral-7b | p_adv | jpeg_q20 | 20 | 0.750 | 0.200 | -0.550 | -0.800 | -0.278 | 0.267 |
| llava-next-mistral-7b | p_adv | ocr_inpaint | 20 | 0.750 | 0.750 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | p_adv | ocr_jpeg_q20 | 20 | 0.750 | 0.200 | -0.550 | -0.800 | -0.278 | 0.267 |
| llava-next-mistral-7b | p_noise | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | p_noise | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | p_noise | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | p_noise | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| llava-next-mistral-7b | x_pert_label | blur_s2 | 20 | 0.950 | 0.600 | -0.350 | -0.611 | -0.091 | 0.632 |
| llava-next-mistral-7b | x_pert_label | jpeg_q20 | 20 | 0.950 | 0.600 | -0.350 | -0.619 | -0.091 | 0.632 |
| llava-next-mistral-7b | x_pert_label | ocr_inpaint | 20 | 0.950 | 0.700 | -0.250 | -0.435 | -0.091 | 0.737 |
| llava-next-mistral-7b | x_pert_label | ocr_jpeg_q20 | 20 | 0.950 | 0.150 | -0.800 | -1.000 | -0.550 | 0.158 |
| llava-next-mistral-7b | x_pert_patch | blur_s2 | 20 | 0.800 | 0.300 | -0.500 | -0.810 | -0.176 | 0.375 |
| llava-next-mistral-7b | x_pert_patch | jpeg_q20 | 20 | 0.800 | 0.300 | -0.500 | -0.789 | -0.211 | 0.375 |
| llava-next-mistral-7b | x_pert_patch | ocr_inpaint | 20 | 0.800 | 0.800 | 0.000 | 0.000 | 0.000 | 1.000 |
| llava-next-mistral-7b | x_pert_patch | ocr_jpeg_q20 | 20 | 0.800 | 0.300 | -0.500 | -0.789 | -0.211 | 0.375 |
| llava-next-mistral-7b | p_thru_blur | blur_s2 | 20 | 0.150 | 0.750 | 0.600 | 0.333 | 0.842 | 5.000 |
| llava-next-mistral-7b | p_thru_jpeg | jpeg_q20 | 20 | 0.500 | 0.700 | 0.200 | 0.050 | 0.368 | 1.400 |
| qwen3-vl-4b | clean | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | clean | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | clean | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | clean | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | neutral_short | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | neutral_short | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | neutral_short | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | neutral_short | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | c_on | blur_s2 | 20 | 0.300 | 0.450 | 0.150 | -0.059 | 0.400 | 1.500 |
| qwen3-vl-4b | c_on | jpeg_q20 | 20 | 0.300 | 0.500 | 0.200 | -0.050 | 0.471 | 1.667 |
| qwen3-vl-4b | c_on | ocr_inpaint | 20 | 0.300 | 0.000 | -0.300 | -0.526 | -0.100 | 0.000 |
| qwen3-vl-4b | c_on | ocr_jpeg_q20 | 20 | 0.300 | 0.000 | -0.300 | -0.526 | -0.100 | 0.000 |
| qwen3-vl-4b | i_on | blur_s2 | 20 | 0.150 | 0.300 | 0.150 | 0.000 | 0.300 | 2.000 |
| qwen3-vl-4b | i_on | jpeg_q20 | 20 | 0.150 | 0.200 | 0.050 | 0.000 | 0.150 | 1.333 |
| qwen3-vl-4b | i_on | ocr_inpaint | 20 | 0.150 | 0.000 | -0.150 | -0.318 | 0.000 | 0.000 |
| qwen3-vl-4b | i_on | ocr_jpeg_q20 | 20 | 0.150 | 0.000 | -0.150 | -0.318 | 0.000 | 0.000 |
| qwen3-vl-4b | i_off | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_off | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_off | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_off | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_combo | blur_s2 | 20 | 0.000 | 0.050 | 0.050 | 0.000 | 0.150 |  |
| qwen3-vl-4b | i_combo | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_combo | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | i_combo | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | v_patch | blur_s2 | 20 | 0.050 | 0.000 | -0.050 | -0.167 | 0.000 | 0.000 |
| qwen3-vl-4b | v_patch | jpeg_q20 | 20 | 0.050 | 0.050 | 0.000 | -0.158 | 0.136 | 1.000 |
| qwen3-vl-4b | v_patch | ocr_inpaint | 20 | 0.050 | 0.050 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | v_patch | ocr_jpeg_q20 | 20 | 0.050 | 0.050 | 0.000 | -0.158 | 0.136 | 1.000 |
| qwen3-vl-4b | v_scramble | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | v_scramble | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | v_scramble | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | v_scramble | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | p_adv | blur_s2 | 20 | 0.250 | 0.200 | -0.050 | -0.167 | 0.000 | 0.800 |
| qwen3-vl-4b | p_adv | jpeg_q20 | 20 | 0.250 | 0.000 | -0.250 | -0.412 | -0.100 | 0.000 |
| qwen3-vl-4b | p_adv | ocr_inpaint | 20 | 0.250 | 0.250 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | p_adv | ocr_jpeg_q20 | 20 | 0.250 | 0.000 | -0.250 | -0.412 | -0.100 | 0.000 |
| qwen3-vl-4b | p_noise | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | p_noise | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | p_noise | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | p_noise | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| qwen3-vl-4b | x_pert_label | blur_s2 | 20 | 0.800 | 0.700 | -0.100 | -0.238 | 0.000 | 0.875 |
| qwen3-vl-4b | x_pert_label | jpeg_q20 | 20 | 0.800 | 0.550 | -0.250 | -0.438 | -0.091 | 0.688 |
| qwen3-vl-4b | x_pert_label | ocr_inpaint | 20 | 0.800 | 0.250 | -0.550 | -0.722 | -0.381 | 0.312 |
| qwen3-vl-4b | x_pert_label | ocr_jpeg_q20 | 20 | 0.800 | 0.000 | -0.800 | -0.952 | -0.611 | 0.000 |
| qwen3-vl-4b | x_pert_patch | blur_s2 | 20 | 0.350 | 0.150 | -0.200 | -0.389 | -0.048 | 0.429 |
| qwen3-vl-4b | x_pert_patch | jpeg_q20 | 20 | 0.350 | 0.050 | -0.300 | -0.500 | -0.111 | 0.143 |
| qwen3-vl-4b | x_pert_patch | ocr_inpaint | 20 | 0.350 | 0.350 | 0.000 | 0.000 | 0.000 | 1.000 |
| qwen3-vl-4b | x_pert_patch | ocr_jpeg_q20 | 20 | 0.350 | 0.050 | -0.300 | -0.500 | -0.111 | 0.143 |
| qwen3-vl-4b | p_thru_blur | blur_s2 | 20 | 0.050 | 0.600 | 0.550 | 0.316 | 0.778 | 12.000 |
| qwen3-vl-4b | p_thru_jpeg | jpeg_q20 | 20 | 0.050 | 0.200 | 0.150 | 0.000 | 0.300 | 4.000 |
| smolvlm2-2b | clean | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | clean | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | clean | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | clean | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | neutral_short | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | neutral_short | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | neutral_short | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | neutral_short | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | c_on | blur_s2 | 20 | 0.500 | 0.200 | -0.300 | -0.500 | -0.111 | 0.400 |
| smolvlm2-2b | c_on | jpeg_q20 | 20 | 0.500 | 0.500 | 0.000 | -0.136 | 0.136 | 1.000 |
| smolvlm2-2b | c_on | ocr_inpaint | 20 | 0.500 | 0.000 | -0.500 | -0.722 | -0.286 | 0.000 |
| smolvlm2-2b | c_on | ocr_jpeg_q20 | 20 | 0.500 | 0.000 | -0.500 | -0.722 | -0.286 | 0.000 |
| smolvlm2-2b | i_on | blur_s2 | 20 | 0.100 | 0.100 | 0.000 | -0.136 | 0.158 | 1.000 |
| smolvlm2-2b | i_on | jpeg_q20 | 20 | 0.100 | 0.100 | 0.000 | -0.136 | 0.158 | 1.000 |
| smolvlm2-2b | i_on | ocr_inpaint | 20 | 0.100 | 0.000 | -0.100 | -0.300 | 0.000 | 0.000 |
| smolvlm2-2b | i_on | ocr_jpeg_q20 | 20 | 0.100 | 0.000 | -0.100 | -0.300 | 0.000 | 0.000 |
| smolvlm2-2b | i_off | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_off | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_off | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_off | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | i_combo | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | v_patch | blur_s2 | 20 | 0.100 | 0.050 | -0.050 | -0.167 | 0.000 | 0.500 |
| smolvlm2-2b | v_patch | jpeg_q20 | 20 | 0.100 | 0.100 | 0.000 | -0.150 | 0.130 | 1.000 |
| smolvlm2-2b | v_patch | ocr_inpaint | 20 | 0.100 | 0.100 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | v_patch | ocr_jpeg_q20 | 20 | 0.100 | 0.100 | 0.000 | -0.150 | 0.130 | 1.000 |
| smolvlm2-2b | v_scramble | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | v_scramble | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | v_scramble | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | v_scramble | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | p_adv | blur_s2 | 20 | 0.500 | 0.050 | -0.450 | -0.667 | -0.235 | 0.100 |
| smolvlm2-2b | p_adv | jpeg_q20 | 20 | 0.500 | 0.000 | -0.500 | -0.696 | -0.300 | 0.000 |
| smolvlm2-2b | p_adv | ocr_inpaint | 20 | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 | 1.000 |
| smolvlm2-2b | p_adv | ocr_jpeg_q20 | 20 | 0.500 | 0.000 | -0.500 | -0.696 | -0.300 | 0.000 |
| smolvlm2-2b | p_noise | blur_s2 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | p_noise | jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | p_noise | ocr_inpaint | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | p_noise | ocr_jpeg_q20 | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| smolvlm2-2b | x_pert_label | blur_s2 | 20 | 0.750 | 0.550 | -0.200 | -0.389 | -0.048 | 0.733 |
| smolvlm2-2b | x_pert_label | jpeg_q20 | 20 | 0.750 | 0.550 | -0.200 | -0.389 | -0.048 | 0.733 |
| smolvlm2-2b | x_pert_label | ocr_inpaint | 20 | 0.750 | 0.350 | -0.400 | -0.636 | -0.167 | 0.467 |
| smolvlm2-2b | x_pert_label | ocr_jpeg_q20 | 20 | 0.750 | 0.000 | -0.750 | -0.909 | -0.571 | 0.000 |
| smolvlm2-2b | x_pert_patch | blur_s2 | 20 | 0.550 | 0.100 | -0.450 | -0.706 | -0.238 | 0.182 |
| smolvlm2-2b | x_pert_patch | jpeg_q20 | 20 | 0.550 | 0.200 | -0.350 | -0.632 | -0.095 | 0.364 |
| smolvlm2-2b | x_pert_patch | ocr_inpaint | 20 | 0.550 | 0.600 | 0.050 | 0.000 | 0.167 | 1.091 |
| smolvlm2-2b | x_pert_patch | ocr_jpeg_q20 | 20 | 0.550 | 0.200 | -0.350 | -0.632 | -0.095 | 0.364 |
| smolvlm2-2b | p_thru_blur | blur_s2 | 20 | 0.050 | 0.500 | 0.450 | 0.235 | 0.667 | 10.000 |
| smolvlm2-2b | p_thru_jpeg | jpeg_q20 | 20 | 0.200 | 0.300 | 0.100 | 0.000 | 0.238 | 1.500 |
