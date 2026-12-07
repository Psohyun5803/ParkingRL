최종 성능 = 마지막 1M 스텝(최종 난이도 구간) 평균, 값 = 시드 평균 ± 95% 신뢰구간 (t 분포)

| Group | Layout | Algo | Seeds | Success | Collision | Timeout | Animal hit | Reward | Steps to full difficulty | Hours |
|---|---|---|---|---|---|---|---|---|---|---|
| par_ppo_base | parallel | ppo | 1 | 0.879 | 0.115 | 0.006 | - | 3.625 | 3.64M | 3.3 |
| perp_a2c_base | perpendicular | a2c | 3 | 0.307 ± 0.037 | 0.440 ± 0.048 | 0.253 ± 0.024 | - | 0.150 ± 0.057 | - | 0.7 |
| perp_a2c_long | perpendicular | a2c | 3 | 0.412 ± 0.064 | 0.309 ± 0.065 | 0.280 ± 0.077 | - | 0.543 ± 0.129 | 9.46M | 2.1 |
| perp_ddpg_base | perpendicular | ddpg | 3 | 0.767 ± 0.447 | 0.080 ± 0.153 | 0.153 ± 0.294 | - | 3.202 ± 2.114 | 0.65M | 4.3 |
| perp_mlppo_base | perpendicular | ppo | 1 | 0.979 | 0.009 | 0.012 | - | 4.164 | 1.96M | 3.6 |
| perp_ppo_base | perpendicular | ppo | 3 | 0.572 ± 0.093 | 0.223 ± 0.024 | 0.205 ± 0.070 | - | 0.900 ± 0.306 | - | 0.6 |
| perp_ppo_clip01 | perpendicular | ppo | 3 | 0.956 ± 0.049 | 0.019 ± 0.015 | 0.025 ± 0.038 | - | 3.744 ± 0.450 | 5.32M | 2.8 |
| perp_ppo_clip03 | perpendicular | ppo | 3 | 0.976 ± 0.022 | 0.007 ± 0.011 | 0.016 ± 0.012 | - | 4.055 ± 0.336 | 4.68M | 2.2 |
| perp_ppo_long | perpendicular | ppo | 3 | 0.982 ± 0.012 | 0.005 ± 0.005 | 0.013 ± 0.007 | - | 4.066 ± 0.192 | 4.21M | 2.1 |
| perp_sac_base | perpendicular | sac | 3 | 0.998 ± 0.000 | 0.001 ± 0.000 | 0.001 ± 0.001 | - | 4.536 ± 0.006 | 0.65M | 7.2 |
| perp_td3_base | perpendicular | td3 | 3 | 0.997 ± 0.002 | 0.002 ± 0.002 | 0.001 ± 0.000 | - | 4.449 ± 0.086 | 0.41M | 4.7 |
| perp_td3_lr1e3 | perpendicular | td3 | 3 | 0.996 ± 0.001 | 0.003 ± 0.001 | 0.001 ± 0.001 | - | 4.423 ± 0.037 | 0.36M | 5.9 |
| perp_td3_lr1e4 | perpendicular | td3 | 3 | 0.997 ± 0.000 | 0.002 ± 0.001 | 0.002 ± 0.000 | - | 4.452 ± 0.023 | 0.71M | 7.0 |
| revani_ppo_base | reverse_animals | ppo | 1 | 0.600 | 0.126 | 0.210 | 0.064 | 2.103 | 5.12M | 3.6 |
| revani_ppo_finetune | reverse_animals | ppo | 1 | 0.911 | 0.037 | 0.008 | 0.044 | 3.696 | 0.02M | 3.6 |
| revani_ppo_wait | reverse_animals | ppo | 1 | 0.929 | 0.021 | 0.003 | 0.047 | 3.663 | 2.82M | 3.8 |
