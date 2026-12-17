import numpy as np

class SeasonalNaive:
    def __init__(self, season_length=24):
        self.season_length = season_length

    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """
        history: array of shape (lookback,) containing past target values.
        Returns: array of shape (horizon,)
        """
        preds = []
        for h in range(horizon):
            # If horizon is 24 and season is 24, h goes 0..23
            # We want the value 24 hours before the target.
            # Target is at history.shape[0] + h. So 24 hours before is history.shape[0] + h - 24
            idx = len(history) + h - self.season_length
            if idx < 0:
                preds.append(history[0]) # Fallback if history is shorter than season
            else:
                preds.append(history[idx])
        return np.array(preds)
