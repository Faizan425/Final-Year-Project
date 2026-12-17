import numpy as np
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

class SARIMABaseline:
    def __init__(self, orders=[(1, 1, 1)], seasonal_period=24):
        self.orders = orders
        self.seasonal_period = seasonal_period
        self.best_order = None
        self.best_seasonal_order = None

    def fit_evaluate(self, train_data: np.ndarray, val_data: np.ndarray, horizon: int):
        warnings.filterwarnings("ignore")
        best_score = float('inf')
        
        # We will test order (p,d,q) with seasonal order (p,d,q, s)
        for order in self.orders:
            # Let's assume seasonal order is similar to non-seasonal or simpler to save time
            # Since s=24 is large, keep seasonal order simple (1,0,0,24) or (0,1,1,24)
            # The spec suggests orders like (0,1,1,24)
            s_order = (order[0], order[1], order[2], self.seasonal_period)
            try:
                # To save time, fit on last 7 days of train
                hist_len = 24 * 7
                train_subset = train_data[-hist_len:] if len(train_data) > hist_len else train_data
                
                model = SARIMAX(train_subset, order=order, seasonal_order=s_order, enforce_stationarity=False, enforce_invertibility=False)
                fitted = model.fit(disp=False)
                
                preds = fitted.forecast(steps=horizon)
                if len(val_data) >= horizon:
                    score = mean_squared_error(val_data[:horizon], preds)
                else:
                    score = mean_squared_error(val_data, preds[:len(val_data)])
                    
                if score < best_score:
                    best_score = score
                    self.best_order = order
                    self.best_seasonal_order = s_order
            except:
                continue
                
        if self.best_order is None:
            self.best_order = self.orders[0]
            self.best_seasonal_order = (self.orders[0][0], self.orders[0][1], self.orders[0][2], self.seasonal_period)
            
        print(f"SARIMA best order selected: {self.best_order}, seasonal: {self.best_seasonal_order}")

    def rolling_forecast(self, history: np.ndarray, horizon: int):
        """
        Produce a forecast for the horizon using the given history.
        To keep it fast, we only use the last 7 days of history to fit SARIMA.
        """
        warnings.filterwarnings("ignore")
        hist_len = 24 * 7
        train_subset = history[-hist_len:] if len(history) > hist_len else history
        
        try:
            model = SARIMAX(train_subset, order=self.best_order, seasonal_order=self.best_seasonal_order, 
                            enforce_stationarity=False, enforce_invertibility=False)
            fitted = model.fit(disp=False)
            return fitted.forecast(steps=horizon)
        except:
            # Fallback to naive
            preds = []
            for h in range(horizon):
                idx = len(history) + h - self.seasonal_period
                preds.append(history[max(0, idx)])
            return np.array(preds)
