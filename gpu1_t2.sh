# Single Encoder (samples 100)
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/single_encoder_seed0_samples100.pt --log_path ./logs_new/single_encoder_seed0_samples100_segformer.json
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/single_encoder_seed1_samples100.pt --log_path ./logs_new/single_encoder_seed1_samples100_segformer.json
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/single_encoder_seed2_samples100.pt --log_path ./logs_new/single_encoder_seed2_samples100_segformer.json

# # Single Encoder (samples 200)
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/single_encoder_seed0_samples200.pt --log_path ./logs_new/single_encoder_seed0_samples200_segformer.json
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/single_encoder_seed1_samples200.pt --log_path ./logs_new/single_encoder_seed1_samples200_segformer.json
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/single_encoder_seed2_samples200.pt --log_path ./logs_new/single_encoder_seed2_samples200_segformer.json

# # Single Encoder (samples 400)
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/single_encoder_seed0_samples400.pt --log_path ./logs_new/single_encoder_seed0_samples400_segformer.json
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/single_encoder_seed1_samples400.pt --log_path ./logs_new/single_encoder_seed1_samples400_segformer.json
# python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/single_encoder_seed2_samples400.pt --log_path ./logs_new/single_encoder_seed2_samples400_segformer.json



GPU=0
EPOCHS=30
LR=5e-5
BATCH=8
LOSS_COEF=0.5
SELECT_METRIC=dice

MODES=("edge" "fft" "dct")
# MODES=("fft_dct_edge")
SAMPLES=(100 200 400)
SEEDS=(0 1 2)

SCRIPT=train_busi_crossattention.py
CKPT_DIR=./checkpoints
LOG_DIR=./logs_new

mkdir -p ${CKPT_DIR}
mkdir -p ${LOG_DIR}

for MODE in "${MODES[@]}"; do
  for N in "${SAMPLES[@]}"; do
    for SEED in "${SEEDS[@]}"; do

      CKPT_PATH=${CKPT_DIR}/${MODE}_seed${SEED}_samples${N}_lre5-5.pt
      LOG_PATH=${LOG_DIR}/${MODE}_seed${SEED}_samples${N}_lr5-5.json

      echo "Running: mode=${MODE}, samples=${N}, seed=${SEED}"

      python3 ${SCRIPT} \
        --epochs ${EPOCHS} \
        --lr ${LR} \
        --batch_size ${BATCH} \
        --mode ${MODE} \
        --samples ${N} \
        --select_metric ${SELECT_METRIC} \
        --gpu ${GPU} \
        --seed ${SEED} \
        --ckpt_path ${CKPT_PATH} \
        --log_path ${LOG_PATH}

    done
  done
done