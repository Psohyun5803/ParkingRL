최종 성능 = 마지막 1M 스텝(최종 난이도 구간) 평균, 값 = 시드 평균 ± 95% 신뢰구간 (t 분포)

| Group | Layout | Algo | Seeds | Success | Collision | Timeout | Animal hit | Reward | Steps to full difficulty | Hours |
|---|---|---|---|---|---|---|---|---|---|---|
| par_ppo_base | parallel | ppo | 1 | 0.867 | 0.126 | 0.007 | - | 3.543 | 3.64M | 3.2 |
| perp_ppo_base | perpendicular | ppo | 1 | 0.979 | 0.009 | 0.012 | - | 4.164 | 1.96M | 3.6 |
| revani_ppo_base | reverse_animals | ppo | 1 | 0.600 | 0.126 | 0.210 | 0.064 | 2.103 | 5.12M | 3.6 |
| revani_ppo_finetune | reverse_animals | ppo | 1 | 0.911 | 0.037 | 0.008 | 0.044 | 3.696 | 0.02M | 3.6 |
