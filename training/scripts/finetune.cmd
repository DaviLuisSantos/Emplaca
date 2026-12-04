@echo off
rem Fine-tune the recognizer on real crops + synthetic, on the CPU. Run from anywhere:
rem     training\scripts\finetune.cmd            start (or restart) run1
rem     training\scripts\finetune.cmd --resume   continue an interrupted run from its last finished epoch
rem Watch it without anything else running:  start data\finetune\run1\dashboard.html
rem Extra arguments are passed on (for example --epochs 20 --threads 8). Output folder: data\finetune\run1
setlocal
set "ROOT=%~dp0..\.."
pushd "%ROOT%\training"
.venv\Scripts\python.exe -u -m placa_train.finetune ^
  --dataset ..\data\real --base ..\data\base\best.pt ^
  --synth ..\data\synth\styled --val-synth ..\data\synth\val_holdout ^
  --baseline-onnx ..\models\recognizer.onnx --out ..\data\finetune\run1 --threads 10 %*
set "CODE=%ERRORLEVEL%"
popd
echo.
echo Finished with exit code %CODE%. See data\finetune\run1\dashboard.html
exit /b %CODE%
