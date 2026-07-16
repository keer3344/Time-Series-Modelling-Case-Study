**German Electricity Demand - Time Series Modelling Case Study**

Forecasting German electricity load (Open Power System Data, country code DE) over a
two-year (104 week) horizon. The weekly series studied here is the overnight off-peak
window mean: for each week the hourly load is averaged across the 00:00 to 05:00 local
hours only. That window is the must-run baseload and reserve-down period, when
pumped-storage units charge and thermal plant sits at minimum dispatch. It sits well
below the plain weekly mean (about 45 GW versus about 55 GW on this data), so the
benchmarks, SARIMA order and error metrics all differ from a full-week study.

**Contents**

- `Keerthana.ipynb` - the full analysis notebook, nine waves, runs top to bottom.
- `requirements.txt` - Python package list.
- `time_series_60min_singleindex.csv` - OPSD 60-minute single-index load file. If it is
  absent the notebook downloads it from the OPSD archive on first run.
- `berlin_daily_temperature.csv` - cached Berlin daily mean 2 m temperature used as the
  representative German location for the temperature covariates.

**What the notebook covers**

- Wave 1: load, slice 2015 to October 2020, convert to Berlin local time, bin to the
  overnight weekly lens and a daily mean series, EDA, additive decomposition (period 52)
  and the full stationarity battery (ADF, ACF, PACF, differencing).
- Wave 2: four benchmarks (mean, naive, seasonal naive, drift) over the 104-week horizon.
- Wave 3: SARIMA chosen by AIC over the full grid p in [0,6], d in [0,2], q in [0,6] with
  a compact seasonal part, parallelised with progress and an ETA, residual diagnostics, a
  95% interval and RMSE/MASE.
- Wave 4: SARIMAX reusing the order plus Berlin temperature, HDD and CDD, labelled a
  conditional forecast because realised future temperature is used.
- Wave 5: two tree models (Random Forest primary, AdaBoost secondary), a recursive
  104-week forecast and a feature importance plot.
- Wave 6: an hourly LSTM with a 168-hour look-back, a units/dropout/learning-rate/layer
  sweep kept on validation loss, and a recursive rollout aggregated back to the overnight
  weekly lens. It is CPU-forced.
- Wave 7: the six analysis questions.
- Wave 8: the consolidated MAE/RMSE/MASE/Bias scoreboard, MASE ratios versus seasonal
  naive, a master plot and regime diagnostics.
- Wave 9: repository notes and the pinned environment.

**How to run**

1. Install the requirements: `pip install -r requirements.txt`.
2. Open `Keerthana.ipynb` in Jupyter or Google Colab and run all cells top to bottom.
3. The full SARIMA grid and the full LSTM sweep are the default. Set `FAST = True` and
   `LSTM_FAST = True` for a quick pass while iterating; leave both False for submission.

**Notes on reproducibility**

- Seeds are fixed. The train/test split is the final 104 weeks in time order and is never
  shuffled. The season length is 52.
- The LSTM runs on CPU: `CUDA_VISIBLE_DEVICES` is set to -1 before TensorFlow is imported,
  which avoids the flaky GPU cast-kernel error on some Colab runtimes and keeps the result
  reproducible.
- Any forecast that consumes realised future temperature (SARIMAX and the tree models) is
  reported as a conditional forecast, since that input is not known at the forecast origin.
