import time
import traceback
import pandas as pd
import pandas_ta as ta
import numpy as np
from dotenv import load_dotenv
import os
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Tuple, Callable
from logging.handlers import RotatingFileHandler
import json
from functools import wraps
import asyncio
import websockets
from collections import deque
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import xgboost as xgbx 
import tensorflow as tf
import gc
import warnings
from datetime import timezone

# Suprimir advertencias
warnings.filterwarnings("ignore", category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Configuración de Logging
class UniqueMessageFilter(logging.Filter):
    def __init__(self):
        super().__init__()
        self.last_message = None
        self.repeat_count = 0

    def filter(self, record):
        msg = record.getMessage()
        if msg == self.last_message:
            self.repeat_count += 1
            return False
        if self.repeat_count > 0:
            record.msg = f"{record.msg} 🔁 x{self.repeat_count}"
        self.last_message = msg
        self.repeat_count = 0
        return True

TRADING_ICONS = {
    "start": "🚀", "success": "✅", "error": "❌", "warning": "⚠️",
    "buy": "🟢", "sell": "🔴", "analysis": "📊", "profit": "💰", "pause": "⏸️",
    "loss": "💸", "data": "📈", "refresh": "🔄", "connection": "🌐",
    "stop": "🛑", "config": "⚙️", "no_signal": "🚫", "trade": "💼", "mr": "®"
}

logging.getLogger().handlers = []
logger = logging.getLogger("TradingBot")
logger.setLevel(logging.INFO)

class ProfessionalFormatter(logging.Formatter):
    def format(self, record):
        record.context = getattr(record, 'context', 'SYS')
        record.short_level = f"[{record.levelname[:4]}]"
        return super().format(record)

formatter = ProfessionalFormatter(
    '%(asctime)s | %(short_level)-6s | %(context)-6s | %(message)s',
    datefmt='%H:%M:%S'
)

file_handler = RotatingFileHandler('trading_bot.log', maxBytes=10*1024*1024, backupCount=3, encoding='utf-8')
file_handler.setFormatter(formatter)
logger.handlers = [file_handler]

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.addFilter(UniqueMessageFilter())

def log_with_context(context: str):
    return logging.LoggerAdapter(logger, {"context": context[:6]})

# Decoradores
def retry(max_retries: int = 3, delay: float = 1.0):
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(1, max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    logger.warning(f"⚠️ {attempt}/{max_retries} 👉 {str(e)}")
                    if attempt == max_retries:
                        raise
                    await asyncio.sleep(delay * attempt)
            return None
        return wrapper
    return decorator

# Configuración
class TradingConfig:
    def __init__(self):
        self._config = {
            'strategy': {
                'enabled': True,
                'rsi_period': 14,
                'macd_params': [12, 26, 9],
                'ema_periods': [5, 13],
                'adx_period': 14,
                'atr_period': 14,
                'bollinger_period': 20,
                'max_concurrent_trades': 5,
                'required_pairs': ["R_100"],
                'min_confidence': 0.65,  # Reducido de 0.65 a 0.55 para más operaciones
                'retrain_interval': 50,
                'min_accuracy': 0.50, #0.40
                'window_size': 150,  # Reducido de 160 a 100 para menos retrasos
                'sequence_length': 20,
                'force_ticks': False,
                'lstm_weight': 0.5,  # Reducido de 0.5 a 0.3
                'xgb_weight': 0.5,   # Aumentado de 0.5 a 0.7
                'max_time_diff': 60, # Reducido de 60 a 30 para datos más frescos
                'min_adx': 25
            },
            'risk': {
                'enabled': True,
                'risk_per_trade': 1.0,  # Aumentado de 1.0 a 2.0
                'max_daily_loss': 0.10, # Reducido de 0.30 a 0.20
                'stop_loss_pips': 5,
                'take_profit_pips': 15, # Aumentado de 10 a 15
                'max_exposure': 0.1,
                'loss_threshold': 0.5,
                'high_confidence_threshold': 0.75,
                'high_confidence_multiplier': 2.0 # Aumentado de 1.5 a 2.0
            },
            'execution': {
                'live_trading': False,
                'trade_duration': 60,
                'analysis_interval': 1,
                'timeframe': 60,
                'asset_refresh': 300
            }
        }
        logger.info(f"⚙️ Configuración cargada")
        logger.info(f"⚙️ loss_threshold configurado en: {self._config['risk']['loss_threshold']}")  # Nuevo log

    def __getattr__(self, name):
        if name in self._config:
            return self._config[name]
        raise AttributeError(f"Section '{name}' not found")

    def get(self, key, default=None):
        return self._config.get(key, default)

# Cliente API
class DerivAPIClient:
    def __init__(self, api_token: str, config: TradingConfig):
        self.api_token = api_token
        self.config = config
        self.websocket = None
        self.balance = 0.0
        self.initial_pairs = []
        self.available_cfd_pairs = ["R_100"]
        self.request_id = 0
        self.connected = False
        self._response_queue = asyncio.Queue()
        self._receive_task = None
        self._reconnect_lock = asyncio.Lock()
        self._last_activity = time.time()
        self._subscriptions = {}

    async def connect(self):
        logger_with_context = log_with_context("API")
        attempts = 0
        max_attempts = 3
        app_id = os.getenv('APP_ID', 'YOUR_TOKEN') ### Placeholder para demo/real
        if not app_id or not self.api_token:
            logger_with_context.error("❌ APP_ID or DERIV_TOKEN not configured in .env")
            raise ValueError("Missing credentials")

        while attempts < max_attempts:
            attempts += 1
            logger_with_context.info(f"🌐 Attempt {attempts}/{max_attempts}")
            try:
                uri = f"wss://ws.derivws.com/websockets/v3?app_id={app_id}"
                self.websocket = await asyncio.wait_for(websockets.connect(uri), timeout=10.0)
                self.connected = True

                if self._receive_task:
                    self._receive_task.cancel()
                    try:
                        await self._receive_task
                    except asyncio.CancelledError:
                        logger_with_context.debug("📥 Receive task cancelled")
                self._receive_task = asyncio.create_task(self._receive_loop())

                self.request_id += 1
                await self._send({"ping": 1, "req_id": self.request_id})
                ping_response = await asyncio.wait_for(self._wait_response(self.request_id, "ping", timeout=10.0), timeout=10.0)
                if not ping_response or 'error' in ping_response or ping_response.get('ping') != "pong":
                    error_msg = ping_response.get('error', {}).get('message', 'No response') if ping_response else 'No response'
                    raise Exception(f"Ping failed: {error_msg}")

                self.request_id += 1
                await self._send({"authorize": self.api_token, "req_id": self.request_id})
                auth_response = await asyncio.wait_for(self._wait_response(self.request_id, "authorize", timeout=15.0), timeout=15.0)
                if not auth_response or 'error' in auth_response:
                    error_msg = auth_response.get('error', {}).get('message', 'No response') if auth_response else 'No response'
                    raise Exception(f"Authorization failed: {error_msg}")

                self.request_id += 1
                await self._send({"balance": 1, "subscribe": 0, "req_id": self.request_id})
                balance_response = await asyncio.wait_for(self._wait_response(self.request_id, "balance", timeout=15.0), timeout=15.0)
                if not balance_response or 'error' in balance_response or 'balance' not in balance_response.get('balance', {}):
                    error_msg = balance_response.get('error', {}).get('message', 'No response') if balance_response else 'No response'
                    raise Exception(f"Balance failed: {error_msg}")
                self.balance = float(balance_response['balance']['balance'])

                self.request_id += 1
                await self._send({"active_symbols": "brief", "product_type": "basic", "req_id": self.request_id})
                symbols_response = await asyncio.wait_for(self._wait_response(self.request_id, "active_symbols", timeout=15.0), timeout=15.0)
                if not symbols_response or 'error' in symbols_response:
                    error_msg = symbols_response.get('error', {}).get('message', 'No response') if symbols_response else 'No response'
                    raise Exception(f"Symbols failed: {error_msg}")
                self.initial_pairs = [symbol['symbol'] for symbol in symbols_response.get('active_symbols', [])
                                      if symbol.get('market') == 'synthetic_index' and symbol.get('exchange_is_open') and not symbol.get('is_trading_suspended')]

                account_type = 'demo' if auth_response.get('authorize', {}).get('is_virtual', 1) else 'real'
                logger_with_context.info(f"🌐 👌 | {account_type} | ${self.balance:.2f} | Pairs: {len(self.initial_pairs)}")
                self._last_activity = time.time()
                return self.initial_pairs

            except Exception as e:
                logger_with_context.error(f"❌ {attempts}/{max_attempts} 👉 {str(e)}")
                await self._cleanup()
                if attempts < max_attempts:
                    logger_with_context.info(f"🔄 Retrying in {5 * attempts} seconds")
                    await asyncio.sleep(5 * attempts)
                else:
                    raise Exception(f"Connection failed after {max_attempts} attempts: {str(e)}")

    async def _receive_loop(self):
        logger_with_context = log_with_context("API")
        while self.connected:
            retry_attempts = 0
            max_retries = 5
            while retry_attempts < max_retries and self.connected:
                try:
                    if time.time() - self._last_activity > 5:
                        self.request_id += 1
                        await self._send({"ping": 1, "req_id": self.request_id})
                        logger_with_context.debug(f"📤 Enviado ping keepalive, req_id: {self.request_id}")
                        self._last_activity = time.time()

                    response = await asyncio.wait_for(self.websocket.recv(), timeout=60.0)
                    parsed_response = json.loads(response)
                    logger_with_context.debug(f"📥 Received message: {parsed_response}")
                    await self._response_queue.put(parsed_response)
                    self._last_activity = time.time()
                    break
                except asyncio.TimeoutError:
                    retry_attempts += 1
                    logger_with_context.warning(f"⚠️ WebSocket timeout in receive loop, attempt {retry_attempts}/{max_retries}")
                    if retry_attempts >= max_retries:
                        logger_with_context.error("❌ Max retries reached in receive loop, attempting to reconnect")
                        await self._reconnect()
                        break
                except websockets.ConnectionClosed as e:
                    logger_with_context.error(f"❌ WebSocket closed unexpectedly: {str(e)}, reconnecting")
                    await self._reconnect()
                    break
                except Exception as e:
                    logger_with_context.error(f"❌ WebSocket error: {str(e)}, reconnecting")
                    await self._reconnect()
                    break

    async def _cleanup(self):
        logger_with_context = log_with_context("API")
        if self.websocket:
            try:
                await self.websocket.close()
            except Exception as e:
                logger_with_context.debug(f"⚠️ Error al cerrar WebSocket: {str(e)}")
            self.websocket = None
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                logger_with_context.debug("📥 Tarea receive_loop cancelada")
        while not self._response_queue.empty():
            await self._response_queue.get()
        self._subscriptions.clear()

    async def _reconnect(self):
        logger_with_context = log_with_context("API")
        async with self._reconnect_lock:
            if not self.connected:
                logger_with_context.info("🔄 WebSocket already disconnected, skipping reconnect")
                return
            logger_with_context.info("🔄 Attempting WebSocket reconnection")
            try:
                await self._cleanup()
                attempts = 0
                max_attempts = 5
                while attempts < max_attempts and self.connected:
                    attempts += 1
                    logger_with_context.info(f"🔄 Reconnect attempt {attempts}/{max_attempts}")
                    try:
                        await self.connect()
                        await asyncio.sleep(1)
                        logger_with_context.info("✅ WebSocket reconnected successfully")
                        return
                    except Exception as e:
                        logger_with_context.error(f"❌ Reconnect attempt {attempts}/{max_attempts} failed: {str(e)}")
                        await asyncio.sleep(1 * attempts)
                logger_with_context.error("❌ Failed to reconnect after max attempts")
                self.connected = False
                raise Exception("WebSocket reconnection failed")
            except Exception as e:
                logger_with_context.error(f"❌ Error during reconnect: {str(e)}")
                self.connected = False
                raise

    async def _send(self, message):
        logger_with_context = log_with_context("API")
        if not self.connected or not self.websocket or self.websocket.closed:
            await self._reconnect()  # Verificar conexión antes de enviar
        self.request_id += 1
        message["req_id"] = self.request_id
        attempts = 0
        max_attempts = 3
        while attempts < max_attempts:
            try:
                if not self.connected or not self.websocket or self.websocket.closed:
                    await self._reconnect()
                await self.websocket.send(json.dumps(message))
                logger_with_context.debug(f"📤 Sent message with req_id {self.request_id}: {message}")
                return self.request_id
            except Exception as e:
                attempts += 1
                logger_with_context.error(f"❌ Send failed (attempt {attempts}/{max_attempts}): {str(e)}")
                if attempts < max_attempts:
                    await asyncio.sleep(1 * attempts)
                    await self._reconnect()
                else:
                    logger_with_context.error(f"❌ Final send attempt failed: {str(e)}")
                    raise
        return None

    async def _wait_response(self, req_id: str, msg_type: str = None, timeout: float = 10.0) -> Optional[dict]:
        logger_with_context = log_with_context("API")
        start_time = time.time()
        retry_attempts = 0
        max_retries = 5
        while time.time() - start_time < timeout and retry_attempts < max_retries:
            try:
                response = await asyncio.wait_for(self._response_queue.get(), timeout=timeout)
                if response.get("req_id") == req_id:
                    if msg_type and response.get("msg_type") != msg_type:
                        logger_with_context.warning(f"⚠️ {response.get('msg_type')} ≠ {msg_type}")
                    logger_with_context.debug(f"📥 Response for req_id {req_id}: {response}")
                    return response
                await self._response_queue.put(response)
            except asyncio.TimeoutError:
                retry_attempts += 1
                logger_with_context.warning(f"⚠️ Timeout waiting for response {req_id} ({msg_type}), attempt {retry_attempts}/{max_retries}")
                if retry_attempts >= max_retries:
                    logger_with_context.error(f"❌ Max retries reached for {req_id}, triggering reconnect")
                    await self._reconnect()
                    break
        logger_with_context.warning(f"⚠️ ⏱️ No response for {req_id} ({msg_type}) after {timeout}s")
        return None

    async def forget_subscription(self, contract_id: str):
        logger_with_context = log_with_context("API")
        subscription_id = self._subscriptions.get(contract_id)
        if not subscription_id:
            logger_with_context.warning(f"⚠️ No subscription ID for contract #{contract_id}")
            return
        try:
            req_id = await self._send({"forget": subscription_id})
            response = await self._wait_response(req_id, "forget", timeout=10.0)
            if response and 'error' not in response:
                logger_with_context.debug(f"📥 Suscripción olvidada para contrato #{contract_id}")
                del self._subscriptions[contract_id]
            else:
                logger_with_context.warning(f"⚠️ Fallo al olvidar suscripción para #{contract_id}: {response.get('error', 'No response')}")
        except Exception as e:
            logger_with_context.error(f"❌ Error al olvidar suscripción #{contract_id}: {str(e)}")

    async def get_balance(self) -> float:
        logger_with_context = log_with_context("API")
        if not self.connected:
            await self._reconnect()
        attempts = 0
        max_attempts = 3
        while attempts < max_attempts:
            attempts += 1
            try:
                req_id = await self._send({"balance": 1})
                response = await self._wait_response(req_id, "balance", timeout=10.0)
                if response and 'balance' in response and 'balance' in response['balance']:
                    self.balance = float(response['balance']['balance'])
                    logger_with_context.info(f"💰 Balance updated: ${self.balance:.2f}")
                    return self.balance
                logger_with_context.warning(f"⚠️ 💰 {attempts}/{max_attempts}")
                if attempts < max_attempts:
                    await asyncio.sleep(2 * attempts)
            except Exception as e:
                logger_with_context.error(f"❌ 💰 {attempts}/{max_attempts} 👉 {str(e)}")
                if attempts < max_attempts:
                    await asyncio.sleep(2 * attempts)
        logger_with_context.warning(f"⚠️ 💰 Returning last known balance: ${self.balance:.2f}")
        return self.balance

    async def place_order(self, asset: str, amount: float, direction: str, atr: float = None) -> Optional[dict]:
        logger_with_context = log_with_context(f"ORD-{asset}")
        try:
            if not self.connected:
                await self._reconnect()

            if asset not in self.available_cfd_pairs:
                logger_with_context.warning(f"⚠️ {asset} 🚫 CFD")
                return None

            contract_type = "CALL" if direction == "call" else "PUT"
            amount = round(amount, 2)
            logger_with_context.info(f"💳 {TRADING_ICONS['buy'] if direction == 'call' else TRADING_ICONS['sell']} {contract_type} | 💲{amount:.2f}")

            buy_params = {
                "buy": 1,
                "price": amount,
                "parameters": {
                    "amount": amount,
                    "basis": "stake",
                    "contract_type": contract_type,
                    "symbol": asset,
                    "duration": self.config.execution['trade_duration'],
                    "duration_unit": "s",
                    "currency": "USD"
                },
                "subscribe": 1  # Asegurar suscripción para monitoreo
            }
            req_id = await self._send(buy_params)
            order = await self._wait_response(req_id, "buy")

            if not order or 'error' in order or 'contract_id' not in order.get('buy', {}):
                logger_with_context.error(f"❌ Ejecución fallida: {order.get('error', 'No response')}")
                return None

            contract_id = str(order['buy']['contract_id'])
            subscription_id = order.get('subscription', {}).get('id')
            if subscription_id:
                self._subscriptions[contract_id] = subscription_id
                logger_with_context.info(f"✅ Suscripción registrada para contrato #{contract_id}: {subscription_id}")
            else:
                logger_with_context.warning(f"⚠️ No se recibió ID de suscripción para contrato #{contract_id}")

            logger_with_context.info(f"✅ {TRADING_ICONS['trade']} Operación ejecutada: Contrato #{contract_id}")
            return order
        except Exception as e:
            logger_with_context.error(f"❌ Ejecución fallida: {str(e)}")
            return None

    async def sell_contract(self, contract_id: str) -> Optional[dict]:
        logger_with_context = log_with_context(f"SELL-{contract_id[-2:]}")
        attempts = 0
        max_attempts = 3
        while attempts < max_attempts:
            try:
                if not self.connected:
                    await self._reconnect()
                await self.forget_subscription(contract_id)
                req_id = await self._send({"sell": int(contract_id), "price": 0})
                response = await self._wait_response(req_id, "sell")
                if response and 'error' in response:
                    logger_with_context.warning(f"⚠️ Cierre fallido: {response.get('error', {}).get('message', 'Unknown error')}")
                    raise Exception(f"Cierre fallido: {response.get('error', {}).get('message', 'Unknown error')}")
                logger_with_context.info(f"✅ Contrato cerrado #{contract_id}")
                return response
            except Exception as e:
                attempts += 1
                logger_with_context.error(f"❌ Intento {attempts}/{max_attempts} 👉 {str(e)}")
                if attempts < max_attempts:
                    await asyncio.sleep(1 * attempts)
                else:
                    logger_with_context.error(f"❌ Cierre fallido tras {max_attempts} intentos")
                    return None
        return None

    async def proposal_open_contract(self, contract_id: int) -> dict:
        logger_with_context = log_with_context("API")
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                request = {
                    "proposal_open_contract": 1,
                    "contract_id": contract_id
                }
                req_id = await self._send(request)
                response = await asyncio.wait_for(self._wait_response(req_id, "proposal_open_contract", timeout=60.0), timeout=60.0)
                if 'error' in response:
                    logger_with_context.error(f"❌ Error en proposal_open_contract (Attempt {attempt}/{max_retries}): {response['error']['message']}")
                    if attempt == max_retries:
                        return {}
                    await asyncio.sleep(2 * attempt)
                    continue
                logger_with_context.debug(f"📥 Respuesta válida: {response}")
                return response.get('proposal_open_contract', {})
            except asyncio.TimeoutError:
                logger_with_context.warning(f"⚠️ ⏱️ Timeout en proposal_open_contract (Attempt {attempt}/{max_retries})")
                if attempt == max_retries:
                    return {}
                await asyncio.sleep(2 * attempt)
            except Exception as e:
                logger_with_context.error(f"❌ Error en proposal_open_contract (Attempt {attempt}/{max_retries}): {str(e)}")
                if attempt == max_retries:
                    return {}
                await asyncio.sleep(2 * attempt)
        return {}

    async def close(self):
        logger_with_context = log_with_context("API")
        if self.websocket and self.connected:
            self.connected = False
            if self._receive_task:
                self._receive_task.cancel()
                try:
                    await self._receive_task
                except asyncio.CancelledError:
                    logger_with_context.debug("📥 Tarea receive_loop cancelada")
            try:
                await self.websocket.close()
            except Exception as e:
                logger_with_context.debug(f"⚠️ Error al cerrar WebSocket: {str(e)}")
            logger_with_context.info("🌐 🛑")

    async def _get_current_price(self, symbol: str) -> Optional[float]:
        logger_with_context = log_with_context("API")
        try:
            request = {
                "ticks": symbol,
                "subscribe": 0
            }
            req_id = await self._send(request)
            response = await self._wait_response(req_id, "tick", timeout=5.0)
            if response and 'tick' in response and 'quote' in response['tick']:
                price = float(response['tick']['quote'])
                logger_with_context.debug(f"📈 Precio actual de {symbol}: {price:.2f}")
                return price
            logger_with_context.warning(f"⚠️ No se pudo obtener precio actual de {symbol}")
            return None
        except Exception as e:
            logger_with_context.error(f"❌ Error obteniendo precio actual de {symbol}: {str(e)}")
            return None

# Estrategia
class HybridTradingStrategy:
    def __init__(self, config: TradingConfig):
        self.config = config
        self.cycle_count = 0
        self.consecutive_puts = 0
        self.consecutive_calls = 0
        self.risk_manager = None
        self.lstm_model = None
        self.xgb_model = None
        self.scaler = StandardScaler()
        self.data_buffer = deque(maxlen=config.strategy['window_size'])
        self.total_predictions = 0
        self.correct_predictions = 0
        self.sequence_length = config.strategy['sequence_length']
        self.lstm_accuracy = 0.5
        self.xgb_accuracy = 0.5
        self.performance_window = deque(maxlen=100)
        self.scaler_fitted = False
        logger_with_context = log_with_context("INIT")
        logger_with_context.info("🤖 Inicializando estrategia híbrida LSTM + XGBoost")

    def calculate_indicators(self, df: pd.DataFrame, fit_scaler: bool = False) -> pd.DataFrame:
        logger_with_context = log_with_context("IND")
        try:
            if not isinstance(df, pd.DataFrame) or df.empty or len(df) < 50:
                logger_with_context.error(f"❌ Datos insuficientes: {len(df) if df is not None else 'None'} velas, mínimo 50 requeridas")
                return pd.DataFrame()

            required_columns = ['open', 'high', 'low', 'close']
            if not all(col in df.columns for col in required_columns):
                logger_with_context.error(f"❌ Columnas faltantes: {', '.join(set(required_columns) - set(df.columns))}")
                return pd.DataFrame()

            df = df.copy()
            logger_with_context.debug(f"Datos de entrada: {df.tail(5)[required_columns].to_dict()}")
            if df[required_columns].isna().any().any() or df[required_columns].eq(None).any().any():
                logger_with_context.error("❌ Columnas requeridas contienen NaN o None")
                return pd.DataFrame()

            if (df[required_columns] <= 0).any().any():
                logger_with_context.error("❌ Datos contienen valores no positivos")
                return pd.DataFrame()
            if df[required_columns].isin([np.inf, -np.inf]).any().any():
                logger_with_context.error("❌ Datos contienen valores infinitos")
                return pd.DataFrame()

            df = df.drop_duplicates(subset=['time']).sort_values('time').reset_index(drop=True)
            df = df.interpolate().bfill()

            try:
                df['rsi'] = ta.rsi(df['close'], length=self.config.strategy['rsi_period'])
                df['rsi'] = df['rsi'].fillna(50)
            except Exception as e:
                logger_with_context.warning(f"⚠️ Error en rsi: {str(e)}")
                df['rsi'] = 50

            try:
                df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=self.config.strategy['atr_period'])
                df['atr'] = df['atr'].clip(lower=0).fillna(1.0)
            except Exception as e:
                logger_with_context.warning(f"⚠️ Error en atr: {str(e)}")
                df['atr'] = 1.0

            try:
                macd = ta.macd(df['close'], fast=self.config.strategy['macd_params'][0], slow=self.config.strategy['macd_params'][1], signal=self.config.strategy['macd_params'][2])
                df['macd'] = macd[f'MACD_{self.config.strategy["macd_params"][0]}_{self.config.strategy["macd_params"][1]}_{self.config.strategy["macd_params"][2]}']
                df['macd_signal'] = macd[f'MACDs_{self.config.strategy["macd_params"][0]}_{self.config.strategy["macd_params"][1]}_{self.config.strategy["macd_params"][2]}']
                df['macd'] = df['macd'].fillna(0)
                df['macd_signal'] = df['macd_signal'].fillna(0)
            except Exception as e:
                logger_with_context.warning(f"⚠️ Error en macd: {str(e)}")
                df['macd'] = 0
                df['macd_signal'] = 0

            try:
                df['ema_fast'] = ta.ema(df['close'], length=self.config.strategy['ema_periods'][0])
                df['ema_fast'] = df['ema_fast'].fillna(df['close'])
            except Exception as e:
                logger_with_context.warning(f"⚠️ Error en ema_fast: {str(e)}")
                df['ema_fast'] = df['close']

            try:
                df['ema_slow'] = ta.ema(df['close'], length=self.config.strategy['ema_periods'][1])
                df['ema_slow'] = df['ema_slow'].fillna(df['close'])
            except Exception as e:
                logger_with_context.warning(f"⚠️ Error en ema_slow: {str(e)}")
                df['ema_slow'] = df['close']

            try:
                adx = ta.adx(df['high'], df['low'], df['close'], length=self.config.strategy['adx_period'])
                df['adx'] = adx['ADX_14']
                df['adx'] = df['adx'].fillna(25)
            except Exception as e:
                logger_with_context.warning(f"⚠️ Error en adx: {str(e)}")
                df['adx'] = 25

            try:
                bb = ta.bbands(df['close'], length=self.config.strategy['bollinger_period'], std=2)
                df['bb_upper'] = bb[f'BBU_{self.config.strategy["bollinger_period"]}_2.0']
                df['bb_lower'] = bb[f'BBL_{self.config.strategy["bollinger_period"]}_2.0']
                df['bb_upper'] = df['bb_upper'].fillna(df['close'])
                df['bb_lower'] = df['bb_lower'].fillna(df['close'])
            except Exception as e:
                logger_with_context.warning(f"⚠️ Error en bollinger_bands: {str(e)}")
                df['bb_upper'] = df['close']
                df['bb_lower'] = df['close']

            df = df.interpolate().bfill()

            features = ['rsi', 'atr', 'macd', 'macd_signal', 'ema_fast', 'ema_slow', 'adx', 'bb_upper', 'bb_lower']
            if df[features].isna().any().any():
                logger_with_context.error("❌ Indicadores contienen NaN después de rellenar")
                return pd.DataFrame()

            scale_features = ['atr', 'macd', 'macd_signal', 'ema_fast', 'ema_slow', 'bb_upper', 'bb_lower']
            try:
                if fit_scaler or not self.scaler_fitted:
                    logger_with_context.info("🔧 Ajustando StandardScaler")
                    self.scaler.fit(df[scale_features])
                    self.scaler_fitted = True
                df[scale_features] = pd.DataFrame(self.scaler.transform(df[scale_features]), columns=scale_features, index=df.index)
                df['atr'] = df['atr'].clip(lower=0)
            except Exception as e:
                logger_with_context.error(f"❌ Error al escalar indicadores: {str(e)}")
                return pd.DataFrame()

            logger_with_context.info(f"📊 Indicadores calculados: {len(df)} velas")
            return df
        except Exception as e:
            logger_with_context.error(f"❌ Error general al calcular indicadores: {str(e)}")
            return pd.DataFrame()

    def prepare_data(self, df: pd.DataFrame) -> tuple:
        logger_with_context = log_with_context("STRAT")
        try:
            if df.empty:
                logger_with_context.error("❌ DataFrame vacío")
                return None, None, None

            features = ['rsi', 'atr', 'macd', 'macd_signal', 'ema_fast', 'ema_slow', 'adx', 'bb_upper', 'bb_lower']
            X = df[features].values
            if np.any(np.isnan(X)) or np.any(np.isinf(X)):
                logger_with_context.error("❌ Datos de entrada contienen NaN o Inf")
                return None, None, None

            sequences = []
            for i in range(len(X) - self.sequence_length):
                sequences.append(X[i:i + self.sequence_length])
            X_lstm = np.array(sequences)

            X_xgb = X[self.sequence_length:]

            price_change = df['close'].shift(-1) - df['close']
            y = np.where(price_change > 0, 1, np.where(price_change < 0, 0, 0))
            y = y[self.sequence_length:]
            valid_idx = ~np.isnan(y)
            X_lstm = X_lstm[valid_idx]
            X_xgb = X_xgb[valid_idx]
            y = y[valid_idx].astype(int)

            logger_with_context.info(f"Class distribution: CALL={np.sum(y == 1)}, PUT={np.sum(y == 0)}")
            logger_with_context.info(f"X_lstm shape: {X_lstm.shape}, X_xgb shape: {X_xgb.shape}, y shape: {y.shape}")

            if len(X_lstm) < 10 or len(X_xgb) < 10:
                logger_with_context.error(f"❌ Datos insuficientes: X_lstm={len(X_lstm)}, X_xgb={len(X_xgb)}")
                return None, None, None

            return X_lstm, X_xgb, y
        except Exception as e:
            logger_with_context.error(f"❌ Error al preparar datos: {str(e)}")
            return None, None, None

    def build_lstm_model(self, input_shape):
        logger_with_context = log_with_context("ML")
        logger_with_context.info("🛠️ Construyendo modelo LSTM")
        model = Sequential([
            Input(shape=input_shape),
            LSTM(128, return_sequences=True, kernel_initializer='he_normal', kernel_regularizer=l2(0.0005)),
            BatchNormalization(),
            Dropout(0.2),
            LSTM(64, return_sequences=True, kernel_initializer='he_normal', kernel_regularizer=l2(0.0005)),
            BatchNormalization(),
            Dropout(0.2),
            LSTM(32, return_sequences=False, kernel_initializer='he_normal', kernel_regularizer=l2(0.0005)),
            BatchNormalization(),
            Dropout(0.2),
            Dense(32, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(0.0005)),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.00005), loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def train_models(self, df: pd.DataFrame) -> bool:
        logger_with_context = log_with_context("ML")
        try:
            logger_with_context.info("📊 Calculando indicadores para entrenamiento")
            start_time = time.time()
            df = self.calculate_indicators(df, fit_scaler=True)
            if df.empty:
                logger_with_context.error("❌ No se calcularon indicadores")
                return False

            logger_with_context.info("📊 Preparando datos")
            X_lstm, X_xgb, y = self.prepare_data(df)
            if X_lstm is None or X_xgb is None or y is None:
                logger_with_context.error("❌ No se prepararon datos")
                return False

            logger_with_context.info("🧠 Entrenando modelo LSTM")
            input_shape = (X_lstm.shape[1], X_lstm.shape[2])
            self.lstm_model = self.build_lstm_model(input_shape)
            early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
            reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=0.000003)
            history = self.lstm_model.fit(
                X_lstm, y,
                epochs=200,
                batch_size=16,
                verbose=0,
                validation_split=0.2,
                callbacks=[early_stopping, reduce_lr]
            )
            lstm_train_accuracy = history.history['accuracy'][-1]
            lstm_val_accuracy = history.history['val_accuracy'][-1]
            logger_with_context.info(f"✅ LSTM entrenado, precisión de entrenamiento: {lstm_train_accuracy:.2f}, precisión de validación: {lstm_val_accuracy:.2f}, tiempo: {time.time() - start_time:.2f}s")
            start_time = time.time()

            logger_with_context.info("🧠 Evaluando XGBoost con validación cruzada")
            xgb_temp = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.015,
                random_state=42,
                eval_metric='auc',
                reg_lambda=2.0,
                reg_alpha=1.0,
                subsample=0.8,
                colsample_bytree=0.8
            )
            cv_scores = cross_val_score(xgb_temp, X_xgb, y, cv=5, scoring='roc_auc')
            logger_with_context.info(f"✅ Validación cruzada XGBoost: AUC medio={np.mean(cv_scores):.2f}, std={np.std(cv_scores):.2f}")

            logger_with_context.info("🧠 Entrenando modelo XGBoost")
            self.xgb_model = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.015,
                random_state=42,
                eval_metric='auc',
                reg_lambda=2.0,
                reg_alpha=1.0,
                subsample=0.8,
                colsample_bytree=0.8
            )
            self.xgb_model.fit(
                X_xgb, y,
                verbose=False
            )
            xgb_accuracy = self.xgb_model.score(X_xgb, y)
            logger_with_context.info(f"✅ XGBoost entrenado, precisión: {xgb_accuracy:.2f}, tiempo: {time.time() - start_time:.2f}s")

            tf.keras.backend.clear_session()  # Liberar memoria
            gc.collect()

            if lstm_val_accuracy < 0.50 or xgb_accuracy < self.config.strategy['min_accuracy']:  # Reducido de 0.55 a 0.50
                logger_with_context.warning(f"⚠️ Precisión baja: LSTM={lstm_val_accuracy:.2f}, XGBoost={xgb_accuracy:.2f}")
                self.lstm_model = None
                self.xgb_model = None
                return False
            return True
        except Exception as e:
            logger_with_context.error(f"❌ Error al entrenar modelos: {str(e)}")
            self.lstm_model = None
            self.xgb_model = None
            return False

    def predict(self, df: pd.DataFrame) -> tuple:
        logger_with_context = log_with_context("STRAT")
        try:
            if self.lstm_model is None or self.xgb_model is None:
                logger_with_context.error("❌ Modelos no entrenados")
                return 0, 0.0

            logger_with_context.info("📊 Calculando indicadores de entrada")
            df = self.calculate_indicators(df, fit_scaler=False)
            if df.empty:
                logger_with_context.error("❌ No se calcularon indicadores")
                return 0, 0.0

            X_lstm, X_xgb, _ = self.prepare_data(df)
            if X_lstm is None or X_xgb is None:
                logger_with_context.error("❌ No se prepararon datos")
                return 0, 0.0

            lstm_prob = self.lstm_model.predict(X_lstm[-1:], verbose=0)[0][0]
            self.lstm_prob = float(lstm_prob)

            xgb_prob = self.xgb_model.predict_proba(X_xgb[-1:])[0][1]
            self.xgb_prob = float(xgb_prob)

            combined_prob = (self.config.strategy.get('lstm_weight', 0.3) * lstm_prob + #0.3
                             self.config.strategy.get('xgb_weight', 0.7) * xgb_prob) #0.7

            prediction = 1 if combined_prob > 0.5 else 0
            confidence = combined_prob if prediction == 1 else 1 - combined_prob

            logger_with_context.info(f"Probabilidad cruda: LSTM={lstm_prob:.4f}, XGBoost={xgb_prob:.4f}, Combinada={combined_prob:.4f} (Pesos: LSTM=0.30, XGB=0.70)")
            logger_with_context.info(f"Predicción: {prediction}, Confianza: {confidence:.2f}")
            return prediction, confidence
        except Exception as e:
            logger_with_context.error(f"❌ Error al predecir: {str(e)}")
            return 0, 0.0

    def _remove_outliers(self, series: pd.Series) -> pd.Series:
        try:
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return series.clip(lower=lower_bound, upper=upper_bound)
        except Exception as e:
            logger.error(f"❌ Error removing outliers: {str(e)}")
            return series

    async def analyze(self, data: pd.DataFrame) -> Optional[Tuple[str, float]]:
        logger_with_context = log_with_context("STRAT")
        logger_with_context.info("🏁 Iniciando análisis")
        try:
            if not isinstance(data, pd.DataFrame) or data.empty or len(data) < self.config.strategy['window_size']:
                logger_with_context.warning(f"⚠️ 📈 🚫 ({len(data) if data is not None else 'None'} velas)")
                return None

            self.cycle_count += 1
            if self.lstm_model is None or self.xgb_model is None or self.cycle_count % self.config.strategy['retrain_interval'] == 0:
                logger_with_context.info("🔄 Reentrenando modelos")
                if not self.train_models(data):
                    logger_with_context.warning("📊 No se pudo entrenar los modelos")
                    return None

            prediction, confidence = self.predict(data)
            if prediction is None:
                logger_with_context.warning("⚠️ Predicción neutral o fallida")
                return None

            if confidence < self.config.strategy['min_confidence']:
                logger_with_context.info(f"🚫 Confianza baja: {confidence:.2f}")
                return None

            indicators = self.calculate_indicators(data.tail(50))
            if indicators.empty or indicators['adx'].iloc[-1] < self.config.strategy['min_adx']:
                logger_with_context.info(f"🚫 Mercado débil: ADX={indicators['adx'].iloc[-1]:.2f}")
                return None

            signal = 'call' if prediction == 1 else 'put'
            logger_with_context.info(f"{'🟢 CALL' if signal == 'call' else '🔴 PUT'} (Confianza: {confidence:.2f})")
            if signal == 'call':
                self.consecutive_calls += 1
                self.consecutive_puts = 0
            else:
                self.consecutive_puts += 1
                self.consecutive_calls = 0

            logger_with_context.debug(f"Consecutivos: CALL={self.consecutive_calls}, PUT={self.consecutive_puts}")
            return signal, confidence
        except Exception as e:
            logger_with_context.error(f"❌ Error en análisis: {str(e)}")
            return None

# Gestión de Riesgo
class RiskManager:
    def __init__(self, config: TradingConfig):
        self.config = config
        self.daily_profit = 0.0
        self.open_trades = 0
        self.total_trades = 0
        self.successful_trades = 0
        self.consecutive_losses = 0
        self.pause_until = None
        self.total_exposure = 0.0
        self.api = None
        self.data_buffer = deque(maxlen=10)

    async def can_trade(self) -> bool:
        logger_with_context = log_with_context("RISK")
        if not self.config.risk['enabled']:
            logger_with_context.info("✅ Riesgo deshabilitado")
            return True

        if self.pause_until and datetime.now() < self.pause_until:
            logger_with_context.warning(f"⚠️ {TRADING_ICONS['pause']} Pausa activa hasta {self.pause_until}")
            return False

        if self.open_trades >= self.config.strategy['max_concurrent_trades']:
            logger_with_context.warning(f"⚠️ Límite de operaciones: {self.open_trades}/{self.config.strategy['max_concurrent_trades']}")
            return False

        balance = await self.get_balance()
        if self.daily_profit <= -balance * self.config.risk['max_daily_loss']:
            logger_with_context.warning(f"⚠️ Límite de pérdida diaria: ${self.daily_profit:.2f}")
            return False

        logger_with_context.info(f"✅ Operación permitida: {self.open_trades} abiertas, profit ${self.daily_profit:.2f}")
        return True

    async def get_balance(self) -> float:
        if self.api is None:
            logger_with_context = log_with_context("RISK")
            logger_with_context.error("❌ API no configurada")
            return 10000.0
        return await self.api.get_balance()

    def calculate_position_size(self, balance: float, confidence: float, atr: float) -> float:
        logger_with_context = log_with_context("RISK")
        try:
            base_amount = self.config.risk['risk_per_trade']
            confidence_factor = min(2.0, 1.0 + (confidence - 0.45) * 2) if confidence > 0.45 else 1.0
            high_confidence_threshold = self.config.risk.get('high_confidence_threshold', 0.75)
            high_confidence_multiplier = self.config.risk.get('high_confidence_multiplier', 2.0)
            if confidence >= high_confidence_threshold:
                confidence_factor *= high_confidence_multiplier
            self.data_buffer.append(atr)
            atr_mean = np.mean(list(self.data_buffer) or [atr])
            if atr_mean <= 0:
                logger_with_context.warning(f"⚠️ ATR promedio no válido: {atr_mean}, usando 1.0")
                atr_mean = 1.0
            volatility_factor = min(1.5, max(0.5, atr / atr_mean))
            amount = base_amount * confidence_factor * volatility_factor
            amount = round(min(amount, balance * self.config.risk['max_exposure']), 2)
            logger_with_context.debug(f"💲 B: ${balance:.0f} | C: {confidence:.2f} | ATR: {atr:.2f} | A: ${amount:.2f}")
            return amount
        except Exception as e:
            logger_with_context.error(f"❌ Error al calcular tamaño de posición: {str(e)}")
            return self.config.risk['risk_per_trade']

    def update_performance(self, result: float, signal: str):
        self.open_trades -= 1
        self.total_exposure -= abs(result)
        self.total_trades += 1
        self.daily_profit += result
        if result > 0:
            self.successful_trades += 1
            self.consecutive_losses = 0
            logger.info(f"{TRADING_ICONS['profit']} +${result:.2f} ({signal.upper()})")
        elif result < 0:
            self.consecutive_losses += 1
            logger.info(f"{TRADING_ICONS['loss']} -${-result:.2f} ({signal.upper()})")
            if self.consecutive_losses >= 7:  # Cambiado de 5 a 7
                self.pause_until = datetime.now() + timedelta(minutes=5)
                logger.warning(f"{TRADING_ICONS['pause']} Pausa 5m")
        else:
            logger.info(f"{TRADING_ICONS['loss']} -${-result:.2f} ({signal.upper()})")

# Bot Principal
class TradingBot:
    def __init__(self, api_token: str):
        self.config = TradingConfig()
        self.api = DerivAPIClient(api_token, self.config)
        self.strategy = HybridTradingStrategy(self.config)
        self.risk_manager = RiskManager(self.config)
        self.risk_manager.api = self.api
        self.strategy.risk_manager = self.risk_manager
        self.running = True
        self.assets = ["R_100"]
        self.last_status_time = None
        self.active_trades = {}

    async def initialize(self):
        logger_with_context = log_with_context("BOT")
        logger_with_context.info(f"🚀 Iniciando Bot")
        try:
            self.initial_pairs = await self.api.connect()
            self.last_refresh = datetime.now()
            self.last_status_time = time.time()
        except Exception as e:
            logger_with_context.error(f"❌ Inicialización fallida: {str(e)}")
            raise

    async def run(self):
        logger_with_context = log_with_context("BOT")
        logger_with_context.info(f"{TRADING_ICONS['start']} Bot iniciado")
        cycle_count = 0
        last_ping = time.time()
        while self.running:
            cycle_start = time.time()
            if time.time() - last_ping > 10:
                try:
                    self.api.request_id += 1
                    await self.api._send({"ping": 1, "req_id": self.api.request_id})
                    response = await asyncio.wait_for(self.api._wait_response(self.api.request_id), timeout=5.0)
                    if response and response.get('ping') == 'pong':
                        logger_with_context.info(f"🌐 Ping OK")
                except Exception as e:
                    logger_with_context.warning(f"⚠️ Error en ping: {str(e)}")
                last_ping = time.time()
            logger_with_context.info(f"🔹 🏳 Ciclo {cycle_count + 1} 🔹")
            for asset in self.assets:
                asset_logger = log_with_context(f"A-{asset}")
                try:
                    asset_logger.info(f"🎯 Analizando {asset}")
                    df = await self._get_market_data(asset)
                    if df is None or df.empty:
                        asset_logger.warning("⚠️ No se obtuvieron datos de mercado")
                        await asyncio.sleep(3)
                        continue

                    asset_logger.info("📲 Procesando señal")
                    result = await self.strategy.analyze(df)
                    if result:
                        signal, confidence = result
                        asset_logger.info(f"▶ Intento de ejecutar {signal.upper()}")
                        await self._execute_trade(asset, signal, confidence, df)
                    else:
                        asset_logger.info(f"{TRADING_ICONS['no_signal']} Sin señal válida")

                    await asyncio.sleep(0.2)

                except Exception as e:
                    asset_logger.error(f"❌ Error en análisis: {str(e)}")

            cycle_time = time.time() - cycle_start
            current_time = time.time()
            if cycle_count % 10 == 0 or (self.last_status_time and (current_time - self.last_status_time) > 60):
                await self._show_status(cycle_start, cycle_count)
                self.last_status_time = current_time
            cycle_count += 1
            logger_with_context.info(f"🔸 ⏲ Duración del ciclo {cycle_time:.2f}s 🔸")
            await asyncio.sleep(max(0, self.config.execution['analysis_interval'] - cycle_time))

    async def _get_market_data(self, symbol: str, count: int = None, granularity: int = None) -> Optional[pd.DataFrame]:
        logger_with_context = log_with_context(f"D-{symbol}")
        attempts = 0
        max_attempts = 5
        api_errors = 0
        use_ticks = self.config.strategy['force_ticks']
        required_candles = self.config.strategy['window_size']
        df_all = pd.DataFrame()
        high_delay_count = 0

        while attempts < max_attempts:
            attempts += 1
            try:
                end_time = int(time.time()) + 60
                start_time = end_time - (required_candles * self.config.execution['timeframe'] * (attempts + 10))
                request = {
                    "ticks_history": symbol,
                    "count": required_candles * 100 if use_ticks else required_candles,
                    "end": str(end_time),
                    "start": str(start_time)
                }
                if use_ticks:
                    request["style"] = "ticks"
                else:
                    request["style"] = "candles"
                    request["granularity"] = self.config.execution['timeframe']
                req_id = await self.api._send(request)
                msg_type = "history" if use_ticks else "candles"
                response = await asyncio.wait_for(self.api._wait_response(req_id, msg_type, timeout=15.0), timeout=15.0)
                if not response or 'error' in response or msg_type not in response:
                    logger_with_context.warning(f"⚠️ 📈 🚫 | Respuesta: {response}")
                    api_errors += 1
                    if api_errors >= 3:
                        logger_with_context.error("❌ Demasiados errores de API, pausando bot")
                        self.running = False
                        return None
                    raise Exception("Error de API")

                if use_ticks:
                    if 'history' not in response or 'prices' not in response['history'] or 'times' not in response['history']:
                        logger_with_context.error("❌ Respuesta de ticks inválida")
                        raise Exception("Respuesta de ticks inválida")
                    ticks = pd.DataFrame({
                        'epoch': response['history']['times'],
                        'quote': response['history']['prices']
                    })
                    logger_with_context.debug(f"📈 Recibidos {len(ticks)} ticks")
                    ticks['time'] = pd.to_datetime(ticks['epoch'], unit='s', utc=True)
                    ticks.set_index('time', inplace=True)
                    df = ticks.resample(f'{self.config.execution["timeframe"]}s').agg({
                        'quote': ['first', 'max', 'min', 'last']
                    }).dropna()
                    df.columns = df.columns.droplevel(0)
                    df.columns = ['open', 'high', 'low', 'close']
                    df = df.reset_index()
                else:
                    df = pd.DataFrame(response['candles'], columns=['epoch', 'open', 'high', 'low', 'close'])
                    df['time'] = pd.to_datetime(df['epoch'], unit='s', utc=True)
                    df = df.drop(columns=['epoch'])

                df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].astype(float)

                invalid_candles = (df['open'] <= 0) | (df['high'] <= 0) | (df['low'] <= 0) | (df['close'] <= 0) | (df['high'] == df['low'])
                if invalid_candles.any():
                    invalid_data = df[invalid_candles][['open', 'high', 'low', 'close']].to_dict()
                    logger_with_context.warning(f"⚠️ Encontradas {invalid_candles.sum()} velas inválidas: {invalid_data}")
                    df = df[~invalid_candles]

                df_all = pd.concat([df_all, df]).drop_duplicates(subset=['time']).sort_values('time').reset_index(drop=True)
                logger_with_context.info(f"📈 {len(df)} velas recibidas, última: {df['time'].iloc[-1] if not df.empty else 'N/A'}, total acumuladas: {len(df_all)}")

                if len(df_all) < required_candles:
                    logger_with_context.warning(f"⚠️ 📈 Datos insuficientes: {len(df_all)}/{required_candles}")
                    if attempts == max_attempts:
                        logger_with_context.error(f"❌ No se pudieron obtener {required_candles} velas tras {max_attempts} intentos")
                        return None
                    await asyncio.sleep(0.2 * attempts)
                    continue

                if not df_all.empty and 'time' in df_all.columns:
                    last_candle_time = df_all['time'].iloc[-1].tz_convert('UTC')
                    current_time = pd.Timestamp.now(tz=timezone.utc)
                    time_diff = (current_time - last_candle_time).total_seconds()
                    logger_with_context.info(f"⏱️ Diferencia de tiempo: {time_diff:.1f}s")
                    if time_diff > 30:
                        high_delay_count += 1
                        logger_with_context.warning(f"⚠️ Retraso alto ({high_delay_count}): {time_diff:.1f}s, aceptado por max_time_diff={self.config.strategy['max_time_diff']}")
                    if time_diff > self.config.strategy['max_time_diff']:
                        logger_with_context.warning(f"⚠️ Datos obsoletos: último timestamp {last_candle_time}, diferencia {time_diff:.1f}s")
                        if attempts == max_attempts:
                            logger_with_context.error(f"❌ Datos obsoletos tras {max_attempts} intentos")
                            return None
                        await asyncio.sleep(0.2 * attempts)
                        continue
                    logger_with_context.info(f"📈 {len(df_all)} | 💲{df_all['close'].iloc[-1]:.2f}")
                    api_errors = 0
                    return df_all
                else:
                    logger_with_context.error("❌ DataFrame vacío o sin columna 'time'")
                    raise Exception("DataFrame inválido")

            except Exception as e:
                logger_with_context.error(f"❌ {attempts}/{max_attempts} 👉 {str(e)}")
                if attempts < max_attempts:
                    await asyncio.sleep(0.2 * attempts)
        return None

    async def _execute_trade(self, asset: str, signal: str, confidence: float, df: pd.DataFrame):
        logger_with_context = log_with_context(f"T-{asset}")
        logger_with_context.info(f"📊 {TRADING_ICONS['buy'] if signal == 'call' else TRADING_ICONS['sell']} Iniciando ejecución de {signal.upper()}")
        if not await self.risk_manager.can_trade():
            logger_with_context.warning(f"⚠️ {TRADING_ICONS['no_signal']} Límite de riesgo alcanzado")
            return

        attempts = 0
        max_attempts = 3
        while attempts < max_attempts:
            attempts += 1
            try:
                balance = await self.api.get_balance()
                indicators = self.strategy.calculate_indicators(df.tail(50))
                if indicators.empty:
                    logger_with_context.error(f"❌ {TRADING_ICONS['error']} Sin indicadores")
                    raise Exception("Sin indicadores")

                amount = self.risk_manager.calculate_position_size(balance, confidence, indicators['atr'].iloc[-1])
                duration = self.config.execution['trade_duration']
                logger_with_context.info(f"📊 {TRADING_ICONS['buy'] if signal == 'call' else TRADING_ICONS['sell']} Ejecutando {signal.upper()} ${amount:.2f} por {duration//60}m (Confianza: {confidence:.2f})")

                result = await self.api.place_order(asset, amount, signal, atr=indicators['atr'].iloc[-1])
                if result is None:
                    logger_with_context.warning(f"⚠️ {TRADING_ICONS['error']} Ejecución fallida")
                    raise Exception("Trade fallido")

                contract_id = str(result['buy']['contract_id'])
                self.active_trades[contract_id] = {
                    'amount': amount,
                    'direction': signal,
                    'start_time': time.time(),
                    'entry_price': await self.api._get_current_price(asset) or indicators['close'].iloc[-1]
                    #'stop_loss': -amount * self.config.risk['loss_threshold']  # Nuevo campo para stop-loss dinámico
                }
                self.risk_manager.open_trades += 1
                logger_with_context.info(f"✅ {TRADING_ICONS['trade']} Operación ejecutada: Contrato #{contract_id}")
                asyncio.create_task(self._monitor_trade(contract_id, amount, signal, asset))
                return

            except Exception as e:
                logger_with_context.error(f"❌ {TRADING_ICONS['error']} Intento {attempts}/{max_attempts}: {str(e)}")
                if attempts < max_attempts:
                    await asyncio.sleep(1 * attempts)
                else:
                    logger_with_context.error(f"⚠️ {TRADING_ICONS['error']} Ejecución fallida tras reintentos")
                    return

    async def _monitor_trade(self, contract_id: str, amount: float, direction: str, asset: str):
             logger_with_context = log_with_context(f"MON-{contract_id[-2:]}")
             duration = self.config.execution['trade_duration']
             start_time = time.time()
             loss_threshold = -amount * self.config.risk['loss_threshold']  # 50% de pérdida
             pip_size = 0.01
             take_profit = self.config.risk['take_profit_pips'] * pip_size * amount  # Ganancia objetivo ajustada por stake
             entry_price = self.active_trades[contract_id]['entry_price']

             logger_with_context.info(f"💼 #{contract_id} ${amount:.2f} ({direction.upper()}) | Umbral pérdida: ${loss_threshold:.2f} | Take-profit: ${take_profit:.2f} | Open trades: {self.risk_manager.open_trades}")

             max_attempts = 20
             attempt = 0
             consecutive_failures = 0
             max_consecutive_failures = 5
             try:
                 while attempt < max_attempts and time.time() - start_time < duration:
                     try:
                         await asyncio.sleep(7)
                         response = await self.api.proposal_open_contract(int(contract_id))
                         attempt += 1
                         logger_with_context.debug(f"📋 Respuesta proposal_open_contract: {response}")
                         if not response or 'proposal_open_contract' not in response:
                             consecutive_failures += 1
                             logger_with_context.warning(f"⚠️ Sin respuesta de API (Intento {attempt}/{max_attempts}, Fallo {consecutive_failures}/{max_consecutive_failures})")
                             if consecutive_failures >= max_consecutive_failures:
                                 logger_with_context.error(f"❌ Demasiados fallos consecutivos, cerrando #{contract_id}")
                                 await self.api.sell_contract(contract_id)
                                 balance_before = await self.api.get_balance()
                                 self.risk_manager.update_performance(-amount, direction)
                                 logger_with_context.info(f"💸 -${amount:.2f} (Cerrado por fallos repetidos)")
                                 balance_after = await self.api.get_balance()
                                 logger_with_context.info(f"💰 Balance actualizado: ${balance_before:.2f} -> ${balance_after:.2f}")
                                 await self.api.forget_subscription(contract_id)
                                 if contract_id in self.active_trades:
                                     del self.active_trades[contract_id]
                                 return
                             continue
                         consecutive_failures = 0
                         result = response.get('proposal_open_contract', {})
               
                         # Verificar si el contrato ya expiró o fue cerrado
                         if result.get('status') == 'sold' or result.get('is_sold', 0) == 1:
                             profit = result.get('profit', 0.0)
                             balance_before = await self.api.get_balance()
                             self.risk_manager.update_performance(profit, direction)
                             if profit > 0:
                                 logger_with_context.info(f"💰 +${profit:.2f} (Cerrado/expirado)")
                             else:
                                 logger_with_context.info(f"💸 -${-profit:.2f} (Cerrado/expirado)")
                             balance_after = await self.api.get_balance()
                             logger_with_context.info(f"💰 Balance actualizado: ${balance_before:.2f} -> ${balance_after:.2f}")
                             await self.api.forget_subscription(contract_id)
                             if contract_id in self.active_trades:
                                 del self.active_trades[contract_id]
                             return

                         current_profit = result.get('profit', 0.0)
                         logger_with_context.debug(f"📈 Current: ${current_profit:.2f}, Loss threshold: ${loss_threshold:.2f}, Take-profit: ${take_profit:.2f}")

                         # Cerrar si la pérdida alcanza el umbral (50%)
                         if current_profit <= loss_threshold:
                             logger_with_context.warning(f"⚠️ Pérdida excede umbral: ${current_profit:.2f} < ${loss_threshold:.2f}")
                             await self.api.sell_contract(contract_id)
                             balance_before = await self.api.get_balance()
                             self.risk_manager.update_performance(current_profit, direction)
                             logger_with_context.info(f"💸 -${-current_profit:.2f} (Cerrado por pérdida)")
                             balance_after = await self.api.get_balance()
                             logger_with_context.info(f"💰 Balance actualizado: ${balance_before:.2f} -> ${balance_after:.2f}")
                             await self.api.forget_subscription(contract_id)
                             if contract_id in self.active_trades:
                                 del self.active_trades[contract_id]
                             return

                         # Cerrar si se alcanza el take-profit
                         if current_profit >= take_profit:
                             logger_with_context.info(f"🎯 Ganancia objetivo alcanzada: ${current_profit:.2f} >= ${take_profit:.2f}")
                             #await self.api.sell_contract(contract_id)
                             balance_before = await self.api.get_balance()
                             self.risk_manager.update_performance(current_profit, direction)
                             logger_with_context.info(f"💰 +${current_profit:.2f} (Cerrado por take-profit)")
                             balance_after = await self.api.get_balance()
                             logger_with_context.info(f"💰 Balance actualizado: ${balance_before:.2f} -> ${balance_after:.2f}")
                             #await self.api.forget_subscription(contract_id)
                             if contract_id in self.active_trades:
                                 del self.active_trades[contract_id]
                             return

                         # Si está en ganancia pero no alcanza el take-profit, continuar
                         if current_profit > 0:
                             logger_with_context.debug(f"📈 En ganancia: ${current_profit:.2f}, esperando vencimiento o take-profit")

                     except Exception as e:
                         logger_with_context.error(f"❌ Intento {attempt}/{max_attempts} 👉 {str(e)}")
                         await asyncio.sleep(7)

                 # Al alcanzar la duración, el trade expira
                 logger_with_context.info(f"⏰ Duración alcanzada ({duration}s) para #{contract_id}")
                 response = await self.api.proposal_open_contract(int(contract_id))
                 profit = response.get('proposal_open_contract', {}).get('profit', -amount)
                 balance_before = await self.api.get_balance()
                 self.risk_manager.update_performance(profit, direction)
                 if profit > 0:
                     logger_with_context.info(f"💰 +${profit:.2f} (Expirado)")
                 else:
                     logger_with_context.info(f"💸 -${-profit:.2f} (Expirado)")
                 balance_after = await self.api.get_balance()
                 logger_with_context.info(f"💰 Balance actualizado: ${balance_before:.2f} -> ${balance_after:.2f}")
                 await self.api.forget_subscription(contract_id)
                 if contract_id in self.active_trades:
                     del self.active_trades[contract_id]

             except Exception as e:
                 logger_with_context.error(f"❌ Error crítico en monitoreo #{contract_id}: {str(e)}")
                 self.risk_manager.open_trades = max(0, self.risk_manager.open_trades - 1)
                 if contract_id in self.active_trades:
                     del self.active_trades[contract_id]

    async def _show_status(self, cycle_start: float, cycle_count: int):
        logger_with_context = log_with_context("STAT")
        elapsed = time.time() - cycle_start
        win_rate = (self.risk_manager.successful_trades / self.risk_manager.total_trades * 100) if self.risk_manager.total_trades > 0 else 0
        try:
            balance = await self.api.get_balance()
        except Exception as e:
            logger_with_context.warning(f"⚠️ 💰 Último balance conocido: ${self.api.balance:.2f}")
            balance = self.api.balance
        recent_trades = self.risk_manager.total_trades - self.risk_manager.successful_trades
        logger_with_context.info(
            f"🔁 Ciclo {cycle_count + 1} | 💼 {self.risk_manager.open_trades}/{self.config.strategy['max_concurrent_trades']} | "
            f"${balance:.2f} | 🎯 {win_rate:.1f}% | 💲 {self.risk_manager.daily_profit:.2f} | "
            f"📉 Pérdidas recientes: {recent_trades} | LSTM Acc: {self.strategy.lstm_accuracy:.2f} | XGB Acc: {self.strategy.xgb_accuracy:.2f}"
        )

    async def _shutdown(self):
        logger_with_context = log_with_context("BOT")
        self.running = False
        logger_with_context.info(f"{TRADING_ICONS['stop']} Bot detenido")
        while self.risk_manager.open_trades > 0:
            logger_with_context.info(f"⏳ {self.risk_manager.open_trades} operaciones abiertas")
            await asyncio.sleep(5)
        await self.api.close()
        logger_with_context.info(f"{TRADING_ICONS['success']} Bot finalizado")

# Ejecución
async def main():
    logger_with_context = log_with_context("MAIN")
    logger_with_context.info(f"{TRADING_ICONS['mr']} TradingBot")
    logger_with_context.info(f"{TRADING_ICONS['start']} Iniciando Bot Deriv R_100")
    load_dotenv()
    api_token = os.getenv("DERIV_TOKEN")
    if not api_token:
        logger_with_context.error(f"❌ 🔑 DERIV_TOKEN no configurado en .env")
        return
    try:
        bot = TradingBot(api_token)
        await bot.initialize()
        await bot.run()
    except Exception as e:
        logger_with_context.error(f"❌ Error fatal: {str(e)}")
        traceback.print_exc()
        raise
    finally:
        await bot._shutdown()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        logger.error(f"❌ Error crítico: {str(e)}")
        traceback.print_exc()
