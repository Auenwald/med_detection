python3 train.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --split 25 --select_metric dice --gpu 4 --seed 0 --ckpt_path ./checkpoints/baseline_seed0_split25.pt --log_path ./logs/baseline_seed0_split25.json
python3 train.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --split 25 --select_metric dice --gpu 4 --seed 1 --ckpt_path ./checkpoints/baseline_seed1_split25.pt --log_path ./logs/baseline_seed1_split25.json
python3 train.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --split 25 --select_metric dice --gpu 1 --seed 2 --ckpt_path ./checkpoints/baseline_seed2_split25.pt --log_path ./logs/baseline_seed2_split25.json


# FFT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 200 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/fft_seed0_samples200.pt --log_path ./logs_cosine_sim/fft_seed0_samples200.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 200 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/fft_seed1_samples200.pt --log_path ./logs_cosine_sim/fft_seed1_samples200.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 200 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/fft_seed2_samples200.pt --log_path ./logs_cosine_sim/fft_seed2_samples200.json

# DCT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 200 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/dct_seed0_samples200.pt --log_path ./logs_cosine_sim/dct_seed0_samples200.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 200 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/dct_seed1_samples200.pt --log_path ./logs_cosine_sim/dct_seed1_samples200.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 200 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/dct_seed2_samples200.pt --log_path ./logs_cosine_sim/dct_seed2_samples200.json

# EDGE
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/edge_seed0_samples400.pt --log_path ./logs_cosine_sim/edge_seed0_samples400.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/edge_seed1_samples400.pt --log_path ./logs_cosine_sim/edge_seed1_samples400.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/edge_seed2_samples400.pt --log_path ./logs_cosine_sim/edge_seed2_samples400.json

# FFT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/fft_seed0_samples400.pt --log_path ./logs_cosine_sim/fft_seed0_samples400.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/fft_seed1_samples400.pt --log_path ./logs_cosine_sim/fft_seed1_samples400.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/fft_seed2_samples400.pt --log_path ./logs_cosine_sim/fft_seed2_samples400.json

# DCT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/dct_seed0_samples400.pt --log_path ./logs_cosine_sim/dct_seed0_samples400.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/dct_seed1_samples400.pt --log_path ./logs_cosine_sim/dct_seed1_samples400.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 400 --loss_coef 0.01 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/dct_seed2_samples400.pt --log_path ./logs_cosine_sim/dct_seed2_samples400.json

##### 0.001 loss coef + cosine sim 

# EDGE
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/edge_seed0_samples100.pt --log_path ./logs_cosine_sim/edge_seed0_samples100_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/edge_seed1_samples100.pt --log_path ./logs_cosine_sim/edge_seed1_samples100_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/edge_seed2_samples100.pt --log_path ./logs_cosine_sim/edge_seed2_samples100_losscoef0p001.json

# FFT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/fft_seed0_samples100.pt --log_path ./logs_cosine_sim/fft_seed0_samples100_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/fft_seed1_samples100.pt --log_path ./logs_cosine_sim/fft_seed1_samples100_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/fft_seed2_samples100.pt --log_path ./logs_cosine_sim/fft_seed2_samples100_losscoef0p001.json

# DCT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/dct_seed0_samples100.pt --log_path ./logs_cosine_sim/dct_seed0_samples100_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/dct_seed1_samples100.pt --log_path ./logs_cosine_sim/dct_seed1_samples100_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 100 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/dct_seed2_samples100.pt --log_path ./logs_cosine_sim/dct_seed2_samples100_losscoef0p001.json

# EDGE
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/edge_seed0_samples200.pt --log_path ./logs_cosine_sim/edge_seed0_samples200_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/edge_seed1_samples200.pt --log_path ./logs_cosine_sim/edge_seed1_samples200_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/edge_seed2_samples200.pt --log_path ./logs_cosine_sim/edge_seed2_samples200_losscoef0p001.json

# FFT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/fft_seed0_samples200.pt --log_path ./logs_cosine_sim/fft_seed0_samples200_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/fft_seed1_samples200.pt --log_path ./logs_cosine_sim/fft_seed1_samples200_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/fft_seed2_samples200.pt --log_path ./logs_cosine_sim/fft_seed2_samples200_losscoef0p001.json

# DCT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/dct_seed0_samples200.pt --log_path ./logs_cosine_sim/dct_seed0_samples200_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/dct_seed1_samples200.pt --log_path ./logs_cosine_sim/dct_seed1_samples200_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 200 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/dct_seed2_samples200.pt --log_path ./logs_cosine_sim/dct_seed2_samples200_losscoef0p001.json

# EDGE
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/edge_seed0_samples400.pt --log_path ./logs_cosine_sim/edge_seed0_samples400_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/edge_seed1_samples400.pt --log_path ./logs_cosine_sim/edge_seed1_samples400_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/edge_seed2_samples400.pt --log_path ./logs_cosine_sim/edge_seed2_samples400_losscoef0p001.json

# FFT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/fft_seed0_samples400.pt --log_path ./logs_cosine_sim/fft_seed0_samples400_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/fft_seed1_samples400.pt --log_path ./logs_cosine_sim/fft_seed1_samples400_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode fft --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/fft_seed2_samples400.pt --log_path ./logs_cosine_sim/fft_seed2_samples400_losscoef0p001.json

# DCT
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/dct_seed0_samples400.pt --log_path ./logs_cosine_sim/dct_seed0_samples400_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 1 --ckpt_path ./checkpoints/dct_seed1_samples400.pt --log_path ./logs_cosine_sim/dct_seed1_samples400_losscoef0p001.json
python3 train_busi_cosine_sim.py --epochs 30 --lr 5e-5 --batch_size 8 --mode dct --samples 400 --loss_coef 0.001 --select_metric dice --gpu 0 --seed 2 --ckpt_path ./checkpoints/dct_seed2_samples400.pt --log_path ./logs_cosine_sim/dct_seed2_samples400_losscoef0p001.json

##### end cosine sim + loss coef 0.001