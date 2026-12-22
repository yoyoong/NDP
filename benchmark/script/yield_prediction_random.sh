NDP_ROOT=/home/hongyuyang_cluster/project/NDP  
MODELS="$NDP_ROOT/benchmark/models"  
DATA="$NDP_ROOT/benchmark/data/Buchwald-Hartwig_Ahneman"  
OUTPUT="$NDP_ROOT/outputs/benchmark/yield_prediction"  
GPU=0  
RUN="rerun_$(date +%Y%m%d_%H%M%S)"

# YieldBERT：默认微调 10 轮  
python -m benchmark.yield_prediction_benchmark \  
--model yieldbert --mode train-eval \  
--checkpoint "$MODELS/yieldbert/pretrained/bert_pretrained" \  
--split-json "$DATA"/split_*_random_5.json \  
--checkpoint-dir "$MODELS/yieldbert/checkpoints/$RUN" \  
--output-dir "$OUTPUT/yieldbert/$RUN" \  
--gpu "$GPU"

# UA-GNN：默认从头训练 500 轮  
python -m benchmark.yield_prediction_benchmark \  
--model ua_gnn --mode train-eval \  
--checkpoint "$MODELS/ua_gnn" \  
--split-json "$DATA"/split_*_random_5.json \  
--checkpoint-dir "$MODELS/ua_gnn/checkpoints/$RUN" \  
--output-dir "$OUTPUT/ua_gnn/$RUN" \  
--gpu "$GPU"

# T5Chem：默认微调 100 轮  
python -m benchmark.yield_prediction_benchmark \  
--model t5chem --mode train-eval \  
--checkpoint "$MODELS/t5chem/pretrained/simple" \  
--split-json "$DATA"/split_*_random_5.json \  
--checkpoint-dir "$MODELS/t5chem/checkpoints/$RUN" \  
--output-dir "$OUTPUT/t5chem/$RUN" \  
--gpu "$GPU"

# MetaRF：默认训练 20 轮  
python -m benchmark.yield_prediction_benchmark \  
--model metarf --mode train-eval \  
--checkpoint "$MODELS/metarf" \  
--split-json "$DATA"/split_*_random_5.json \  
--checkpoint-dir "$MODELS/metarf/checkpoints/$RUN" \  
--output-dir "$OUTPUT/metarf/$RUN" \  
--gpu "$GPU"

# ReaMVP：默认微调 50 轮  
python -m benchmark.yield_prediction_benchmark \  
--model reamvp --mode train-eval \  
--checkpoint "$MODELS/reamvp/pretrained/rnn_geo" \  
--split-json "$DATA"/split_*_random_5.json \  
--checkpoint-dir "$MODELS/reamvp/checkpoints/$RUN" \  
--output-dir "$OUTPUT/reamvp/$RUN" \  
--gpu "$GPU"

# HiCLR：默认全参数微调 200 轮，使用此前确认的条件合并 SMILES 版本  
python -m benchmark.yield_prediction_benchmark \  
--model hiclr --mode train-eval \  
--checkpoint "$MODELS/hiclr/pretrained/hiclr" \  
--split-json "$DATA"/split_*_random_5.json \  
--checkpoint-dir "$MODELS/hiclr/checkpoints/$RUN" \  
--output-dir "$OUTPUT/hiclr/$RUN" \  
--gpu "$GPU"

# AlignReact：使用预训练条件 GIN，默认训练 200 轮  
python -m benchmark.yield_prediction_benchmark \  
--model alignreact --mode train-eval \  
--checkpoint "$MODELS/alignreact/pretrained/condition_gin" \  
--split-json "$DATA"/split_*_random_5.json \  
--checkpoint-dir "$MODELS/alignreact/checkpoints/$RUN" \  
--output-dir "$OUTPUT/alignreact/$RUN" \  
--gpu "$GPU"