# Trading Bot for Deriv API 📈💹

This project is an automated trading bot integrated with the Deriv API, designed for synthetic indices (e.g., R_100) using MetaTrader5 concepts. It employs a hybrid strategy combining LSTM and XGBoost models for price prediction, with technical indicators (RSI, MACD, Bollinger Bands) and risk management.

## Features
- **Prediction:** Hybrid LSTM + XGBoost model for call/put signals.
- **Indicators:** RSI, MACD, EMA, ADX, ATR, Bollinger Bands.
- **Risk Management:** Stop-loss, take-profit, max daily loss limits.
- **Real-time:** WebSocket connection to Deriv API (demo mode).
- **Logging:** Detailed logs for debugging and performance tracking.

## Technologies
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-00A000?style=flat&logo=xgboost&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)

## How It Works
1. **Data Collection:** Fetches historical tick/candle data via Deriv WebSocket.
2. **Analysis:** Calculates indicators and predicts using trained models.
3. **Execution:** Places trades (demo mode) with calculated position sizes.
4. **Monitoring:** Tracks profit/loss and closes trades based on thresholds.

## Setup
1. Clone the repo: `git clone https://github.com/Ngalindor/trading-bot-metatrader5.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file with your Deriv API token (demo account recommended) 
4. Change line 179 with your `app_ID`

## Results
- **Demo Performance:** Tested with a demo account (results vary).

## Limitations
- Uses a demo account (real trading disabled by default).
- Requires stable internet for WebSocket connection.
- Not optimized for high-frequency trading yet.

## Future Improvements
- Add real-time visualization (e.g., Matplotlib dashboard).
- Implement backtesting with historical data.
- Optimize model retraining interval.

## License
[MIT](LICENSE)