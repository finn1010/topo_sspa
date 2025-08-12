#!/bin/bash
DATASET_NAME="ST000695"
SAVE_PATH="/Users/finnkane/Desktop/topo_sspa_finn/R5_pway_importance/data"
MIN_ENTITY=5
N_TRIALS=5
K_CV=5
BASE_SEED=42
PHENOTYPE='CASE_CONTROL'

for dr in pca
do
  for net in reaction
  do
    echo "rn with dr_method=$dr and network_method=$net"
    python R2_cv/run_cv_efficient.py \
      --dataset_name $DATASET_NAME \
      --network_method $net \
      --save_path $SAVE_PATH \
      --n_trials $N_TRIALS \
      --k_cv $K_CV\
      --dr_method $dr \
      --network_method $net \
      --phenotype $PHENOTYPE \
      --save_name ${DATASET_NAME}_${dr}_${net}
  done
done
