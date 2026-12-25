source ~/.bashrc
conda activate test
cd /home/hongyuyang_cluster/project/NDP

# 一般产率预测

# Embedding
python -m src.data.prepare_data --config configs/data.yaml

python -m src.data.prepare_buchwald_hartwig_ahneman --split-name Test1 Test2 Test3 Test4 Plate1 Plate2 Plate3 Plate2 Plate2_new --cpu

# 训练
python train.py --config configs/yield_predict.yaml --gpu 3

python train.py --config configs/yield_predict_finetune.yaml --gpu 3

# 评估
python -m src.scripts.run_yield_prediction --ratios 70:30 50:50 30:70 20:80 10:90 5:95 --representation role_aware_morgan --gpu 3
python -m src.scripts.run_yield_prediction --splits all --representation role_aware_morgan --gpu 3