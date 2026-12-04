# Fine-tune a synthetic-only recognizer checkpoint on the real crops of every site, in ONE run, the same way for every model
# width (so widths can be compared): reviewed labels, tiled crops, crops chosen by the best recognizer so far, majority relabel.
#   bash training/scripts/width_finetune.sh rec7_w16 data/base/best.pt
#   bash training/scripts/width_finetune.sh rec7_w32 data/kaggle/base_w32.pt
# Output: data/combined/<name> (dashboard.html inside). Expects data/combined from the training chains.
set -e
cd "$(dirname "$0")/.."   # training/
NAME=$1; BASE=../${2#../}
.venv/Scripts/python.exe -u -m placa_train.finetune --dataset ../data/combined --base "$BASE" \
  --synth ../data/synth/styled --val-synth ../data/synth/val_holdout --baseline-onnx ../models/recognizer.onnx \
  --select-model ../data/combined/rec6a/recognizer_candidate.onnx --relabel --extra-crops split_crops_tiled.csv \
  --out ../data/combined/$NAME --threads 10 "${@:3}"
