@echo off
setlocal

REM ---- OpenMP workaround for Windows ----
set KMP_DUPLICATE_LIB_OK=TRUE

REM ---- Step 2: preprocess farm ----
python .\src\preprocess_farm.py --config .\configs\exp_farm.yaml

REM ---- Step 3/4/5/7: datasets + baselines + summary ----
python .\src\make_dataset_farm.py --config .\configs\exp_farm.yaml
python .\src\baseline_persistence_strict.py --config .\configs\exp_farm.yaml --split test
python .\src\baseline_arima.py --config .\configs\exp_farm.yaml --split test
python .\src\eval_summary_test.py --config .\configs\exp_farm.yaml
python .\src\eval_horizon_detail.py --config .\configs\exp_farm.yaml
python .\src\export_horizon_csv.py --config .\configs\exp_farm.yaml

REM ---- Step 10: ablation (optional: comment out if too slow) ----
python .\src\make_dataset_farm.py --config .\configs\exp_farm.yaml --tag no_meteo --use_p_farm_in 1 --use_meteo 0 --use_time 1 --use_valid_ratio 1
python .\src\train_gru.py --config .\configs\exp_farm.yaml --tag no_meteo
python .\src\eval_ablation_gru.py --config .\configs\exp_farm.yaml --tags base no_meteo no_time no_valid_ratio no_pf_in

REM ---- Step 11: LSTM compare (optional) ----
python .\src\train_lstm.py --config .\configs\exp_farm.yaml --tag no_meteo
python .\src\eval_compare_preds.py --out_dir outputs\runs --pairs gru_no_meteo=outputs\runs\gru_no_meteo\pred_test.npz lstm_no_meteo=outputs\runs\lstm_no_meteo\pred_test.npz

REM ---- Step 13: make report ----
python .\src\make_report_md.py

echo.
echo [OK] Pipeline finished. Check outputs\report\report.md
endlocal
