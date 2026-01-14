# Single Encoder (samples 100)
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/single_encoder_seed0_samples100.pt --log_path ./logs_ce_dice/single_encoder_seed0_samples100_segformer.json
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/single_encoder_seed1_samples100.pt --log_path ./logs_ce_dice/single_encoder_seed1_samples100_segformer.json
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/single_encoder_seed2_samples100.pt --log_path ./logs_ce_dice/single_encoder_seed2_samples100_segformer.json

# Single Encoder (samples 200)
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/single_encoder_seed0_samples200.pt --log_path ./logs_ce_dice/single_encoder_seed0_samples200_segformer.json
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/single_encoder_seed1_samples200.pt --log_path ./logs_ce_dice/single_encoder_seed1_samples200_segformer.json
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/single_encoder_seed2_samples200.pt --log_path ./logs_ce_dice/single_encoder_seed2_samples200_segformer.json

# Single Encoder (samples 400)
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/single_encoder_seed0_samples400.pt --log_path ./logs_ce_dice/single_encoder_seed0_samples400_segformer.json
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/single_encoder_seed1_samples400.pt --log_path ./logs_ce_dice/single_encoder_seed1_samples400_segformer.json
python3 train_busi_ce_dice.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/single_encoder_seed2_samples400.pt --log_path ./logs_ce_dice/single_encoder_seed2_samples400_segformer.json
