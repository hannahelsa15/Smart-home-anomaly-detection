import numpy as np
import tensorflow as tf
from pathlib import Path

class GRUAutoencoderVerifier:
    def __init__(self, model_path="ml/models/gru_autoencoder.h5"):
        self.model_path = Path(model_path)
        self.model = None
        self.load_model()

    def load_model(self):
        if self.model_path.exists() and self.model_path.stat().st_size > 0:
            try:
                self.model = tf.keras.models.load_model(str(self.model_path))
                print("GRU Autoencoder verification model loaded successfully.")
            except Exception as e:
                print(f"Warning: Could not load GRU model weights ({e}). Running in mock validation mode.")
                self.model = None
        else:
            print("GRU model file not found or empty. Running in mock validation mode.")

    def verify_sequence(self, feature_window):
        """
        Takes a sequence window of feature vectors, passes it through the autoencoder,
        and computes reconstruction error (MSE) to verify anomalies.
        """
        if self.model is None:
            return True, 0.0000

        window_array = np.array(feature_window, dtype=np.float32)
        if len(window_array.shape) == 2:
            window_array = np.expand_dims(window_array, axis=0)
            
        reconstruction = self.model.predict(window_array, verbose=0)
        mse = np.mean(np.power(window_array - reconstruction, 2))
        
        reconstruction_threshold = 0.05
        is_valid_temporal = mse <= reconstruction_threshold
        
        return is_valid_temporal, float(mse)

if __name__ == "__main__":
    verifier = GRUAutoencoderVerifier()
    dummy_window = np.zeros((10, 23))
    valid, error = verifier.verify_sequence(dummy_window)
    print(f"Verification Test -> Valid Temporal Pattern: {valid} | Reconstruction Error: {error:.5f}")
