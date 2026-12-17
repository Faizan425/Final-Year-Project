import numpy as np
import warnings
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

class ARIMABaseline:
    def __init__(self, orders=[(1, 1, 1)]):
        self.orders = orders
        self.best_order = None
        self.best_model = None

    def fit_evaluate(self, train_data: np.ndarray, val_data: np.ndarray, horizon: int):
        warnings.filterwarnings("ignore")
        best_score = float('inf')
        
        # We need a small validation set to pick the best order.
        # We will use the last part of train_data as history, and val_data as test for tuning.
        # This is a simplified approach to keep runtime manageable.
        
        for order in self.orders:
            try:
                model = ARIMA(train_data, order=order)
                fitted = model.fit()
                
                # We can't do full rolling origin on validation during search because it's too slow.
                # Just do a single multi-step forecast to pick the order.
                preds = fitted.forecast(steps=horizon)
                if len(val_data) >= horizon:
                    score = mean_squared_error(val_data[:horizon], preds)
                else:
                    score = mean_squared_error(val_data, preds[:len(val_data)])
                    
                if score < best_score:
                    best_score = score
                    self.best_order = order
            except:
                continue
                
        if self.best_order is None:
            self.best_order = self.orders[0]
            
        print(f"ARIMA best order selected: {self.best_order}")

    def rolling_forecast(self, history: np.ndarray, horizon: int):
        """
        Produce a forecast for the horizon using the given history.
        This fits the model on the provided history.
        """
        warnings.filterwarnings("ignore")
        try:
            model = ARIMA(history, order=self.best_order)
            fitted = model.fit()
            return fitted.forecast(steps=horizon)
        except:
            # Fallback to naive if it fails to converge
            preds = []
            for h in range(horizon):
                idx = len(history) + h - 24
                preds.append(history[max(0, idx)])
            return np.array(preds)
