# Weather Forecasting with RNN and LSTM

This project forecasts the air temperature **24 hours ahead** from the last 5 days of weather data, and compares a SimpleRNN with an LSTM.

**Notebook:** [`RNN_LSTM_Weather_Forecasting.ipynb`](RNN_LSTM_Weather_Forecasting.ipynb) · [Open in Colab](https://colab.research.google.com/drive/1yYv4SNjm73_pbrI4yDv1aKNWIvqd_7zC)

## 1. Introduction

An RNN reads a sequence one step at a time and carries a hidden state from step to step, so it can learn from time-series data. Over long sequences, a SimpleRNN suffers from vanishing gradients and forgets early inputs. An LSTM adds a cell state with forget, input and output gates, which helps it keep information across many time steps.

## 2. Case Description

Temperature forecasts help farmers plan irrigation and harvests, power companies plan electricity demand, and logistics teams protect temperature-sensitive goods. Weather is sequential: each hour depends on the hours before it, with daily and yearly cycles. This makes it a natural fit for RNN and LSTM.

- **Input:** 120 hourly readings × 19 features
- **Output:** temperature (°C) 24 hours after the last reading
- **Metric:** Mean Absolute Error (MAE) in °C on unseen test data
- **Baseline:** "same as yesterday" (the current temperature, which is the same hour one day before the target)

## 3. Data Description

[Jena Climate dataset](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip): 420,551 readings taken every 10 minutes (2009–2016) at the Max Planck Institute for Biogeochemistry weather station in Jena, Germany. It has 14 variables, including pressure, temperature, humidity, vapor pressure, air density, wind speed and wind direction.

Preprocessing:
1. Resampled to hourly (70,091 rows)
2. Replaced the wind speed error code −9999 with 0
3. Converted wind speed and direction into x/y vectors
4. Added sine/cosine signals for time of day and time of year (19 features in total)
5. Split by time: 70% train (2009–2014), 20% validation, 10% test (Mar–Dec 2016), scaled with training statistics only

## 4. Performance Analysis

| Model | Test MAE (°C) | vs baseline | Parameters | Time per epoch (CPU) |
|---|---|---|---|---|
| Naive baseline | 2.38 | – | – | – |
| SimpleRNN (64) | 2.12 | 11.2% better | 5,441 | ~9 s |
| LSTM (64 → 32) | **2.10** | **12.0% better** | 33,953 | ~32 s |

- Both models beat the baseline, so they learned real weather patterns beyond simple repetition.
- The LSTM gave the lowest error, but only 0.02 °C ahead of the SimpleRNN, with 6× more parameters and about 3.5× longer training.
- Both reached their best validation loss at epoch 3, and early stopping ended training at epoch 6, so more epochs would not help.
- The small gap suggests most of the useful signal is in the recent hours and the daily cycle. Longer windows or multi-step outputs are where the LSTM's memory should matter more.

Results come from one run with seed 42 on CPU. Numbers on a Colab GPU may differ slightly.

## 5. Coding

The full code is in [`RNN_LSTM_Weather_Forecasting.ipynb`](RNN_LSTM_Weather_Forecasting.ipynb). To run it, open the notebook in Google Colab, choose `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. The dataset downloads automatically.

**Tech stack:** Python, TensorFlow/Keras, pandas, NumPy, Matplotlib
