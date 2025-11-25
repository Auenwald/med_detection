python3 train_busi_crossattention.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --split 100 --select_metric dice --gpu 0 --seed 0 --ckpt_path ./checkpoints/busi_edge_seed0_split100.pt --log_path ./logs/busi_edge_seed0_split100.json
python3 train_crossattention.py --epochs 30 --lr 5e-5 --batch_size 8 --mode edge --split 100 --select_metric dice --gpu 1 --seed 1 --ckpt_path ./checkpoints/edge_seed1_split100.pt --log_path ./logs/edge_seed1_split100.json

