import joblib
import mlflow.pyfunc
from model.calibration import apply_calibration
import pandas as pd
import torch
import json

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder

from model.classifier import SleepClassifier


class SleepRiskPredictor(mlflow.pyfunc.PythonModel):
    """
    Custom MlFlow wrapper to bundle scikit-learn scaler,
    label encoder, and torch model
    """

    def load_context(self, context):
        """Loads artifacts scaler and checkpoint into memory on startup"""

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.scaler: ColumnTransformer = joblib.load(context.artifacts["scaler"])
        self.label_encoder: LabelEncoder = joblib.load(
            context.artifacts["label_encoder"]
        )

        # Explicitly map the checkpoint location to the target hardware device
        self.model = SleepClassifier.load_from_checkpoint(
            context.artifacts["checkpoint"], map_location=self.device
        )
        self.model.to(self.device)
        self.model.eval()

        # Since older versions won't have calibration artifact, probabilities
        # will fall back to plain softmax
        calibration_path = context.artifacts.get("calibration")
        self.calibration = (
            json.loads(Path(calibration_path).read_text()) if calibration_path else None
        )

    def _logits(self, model_input: pd.DataFrame) -> torch.Tensor:
        """
        Scale the input and run the prediction. Return raw logits
        """
        X_scaled = self.scaler.transform(model_input)

        if hasattr(X_scaled, "toarray"):
            X_scaled = X_scaled.toarray()
        elif hasattr(X_scaled, "to_numpy"):
            X_scaled = X_scaled.to_numpy()

        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            return self.model(X_tensor)

    def predict(self, context, model_input: pd.DataFrame) -> list[str]:
        """
        Predicted labels from model. Uses argmax of raw logits. Labels
        will keep recall favouring behavious from class-weighted training
        """

        predictions = torch.argmax(self._logits(model_input), dim=1)
        string_result = self.label_encoder.inverse_transform(predictions.cpu().numpy())

        return string_result.tolist()

    def predict_proba(self, model_input: pd.DataFrame) -> pd.DataFrame:
        """
        Calibrated class probabilities, one column per class

        These will reflect real-world class frequencies. The most probable class
        can differ from the label returned by predict() for borderline cases
        """
        logits = self._logits(model_input).cpu().numpy()
        probs = apply_calibration(logits, self.calibration)

        return pd.DataFrame(
            probs, columns=list(self.label_encoder.classes_), index=model_input.index
        )
