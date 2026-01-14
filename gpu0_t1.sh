#!/bin/bash

GPU=0
EPOCHS=30
LR=5e-5
BATCH=8
LOSS_COEF=0.5
SELECT_METRIC=dice

MODES=("edge" "fft" "dct")
SAMPLES=(100 200 400)
SEEDS=(0 1 2)

SCRIPT=train_busi_cosine_sim.py
CKPT_DIR=./checkpoints
LOG_DIR=./logs_cosine_sim

mkdir -p ${CKPT_DIR}
mkdir -p ${LOG_DIR}

for MODE in "${MODES[@]}"; do
  for N in "${SAMPLES[@]}"; do
    for SEED in "${SEEDS[@]}"; do

      CKPT_PATH=${CKPT_DIR}/${MODE}_seed${SEED}_samples${N}_cosine_sim_loss_coef05.pt
      LOG_PATH=${LOG_DIR}/${MODE}_seed${SEED}_samples${N}_cosine_sim_loss_coef05.json

      echo "Running: mode=${MODE}, samples=${N}, seed=${SEED}"

      python3 ${SCRIPT} \
        --epochs ${EPOCHS} \
        --lr ${LR} \
        --batch_size ${BATCH} \
        --mode ${MODE} \
        --samples ${N} \
        --loss_coef ${LOSS_COEF} \
        --select_metric ${SELECT_METRIC} \
        --gpu ${GPU} \
        --seed ${SEED} \
        --ckpt_path ${CKPT_PATH} \
        --log_path ${LOG_PATH}

    done
  done
done
