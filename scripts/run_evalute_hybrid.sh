# Run from repo root: cd .../Multi-view_DBRpred && bash scripts/run_evalate_hybrid.sh
###
 # @Author: Sicen Liu
 # @Date: 2026-05-11 17:54:58
 # @LastEditTime: 2026-12-02 17:20:10
 # @FilePath: /liusicen/mygithub/UniDBind/scripts/run_evalute_hybrid.sh
 # @Description: 
 # 
 # Copyright (c) 2026 by ${liusicen_cs@outlook.com}, All Rights Reserved. 
### 
# Must match training PSSM location (see train_summary.json / checkpoint args); otherwise
# evaluate_hybrid defaults pssm_root=data_root and PSSM files are not found → zeros → wrong metrics.
python -m mv_dbrpred.evaluate_hybrid \
  --checkpoint /YOUR_PATH/model.pt \
  --data_root /YOUR_PATH/ \
  --pssm_root /YOUR_PATH/ \
  --split test \
  --out_dir /YOUR_PATH/ \
  --num_experts 14 \
  --batch_size 4 