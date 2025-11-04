"""
SVM training module with hyperparameter search and evaluation metrics.
"""

import json
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)

from .utils import setup_logger, timing_decorator


logger = setup_logger(__name__)


class SVMTrainer:
    """
    Trains and evaluates SVM classifier for face detection.
    """
    
    def __init__(self, 
                 svm_type: str = 'linear',
                 random_state: int = 42):
        """
        Initialize SVM trainer.
        
        Args:
            svm_type: Type of SVM ('linear' or 'rbf', default: 'linear')
            random_state: Random seed for reproducibility
        """
        self.svm_type = svm_type
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.svm = None
        self.best_params = None
        
        logger.info(f"Initialized SVM trainer (type={svm_type})")
    
    @timing_decorator
    def train(self, 
             X_train: np.ndarray, 
             y_train: np.ndarray,
             X_val: Optional[np.ndarray] = None,
             y_val: Optional[np.ndarray] = None,
             param_grid: Optional[Dict] = None) -> 'SVMTrainer':
        """
        Train SVM with hyperparameter search using cross-validation.
        
        Args:
            X_train: Training features (N x D)
            y_train: Training labels (N,)
            X_val: Optional validation features for final evaluation
            y_val: Optional validation labels
            param_grid: Optional custom parameter grid for grid search
            
        Returns:
            Self (for method chaining)
        """
        # Standardize features
        logger.info("Standardizing features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Define parameter grid based on SVM type
        if param_grid is None:
            if self.svm_type == 'linear':
                param_grid = {
                    'C': [0.01, 0.1, 1.0, 10.0, 100.0]
                }
            else:  # rbf
                param_grid = {
                    'C': [0.1, 1.0, 10.0, 100.0],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
                }
        
        # Create base estimator
        if self.svm_type == 'linear':
            base_estimator = LinearSVC(
                random_state=self.random_state,
                max_iter=2000,
                dual=True  # Use dual formulation for better performance with more samples than features
            )
        else:
            base_estimator = SVC(
                kernel='rbf',
                random_state=self.random_state,
                probability=True  # Enable probability estimates for ROC-AUC
            )
        
        # Grid search with 5-fold CV
        logger.info(f"Starting grid search with 5-fold CV...")
        logger.info(f"Parameter grid: {param_grid}")
        
        grid_search = GridSearchCV(
            base_estimator,
            param_grid,
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=2
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        self.svm = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best CV F1 score: {grid_search.best_score_:.4f}")
        
        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_pred = self.svm.predict(X_val_scaled)
            
            val_metrics = self.compute_metrics(y_val, y_pred, X_val_scaled)
            logger.info(f"Validation metrics: {val_metrics}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels for input features.
        
        Args:
            X: Input features (N x D)
            
        Returns:
            Predicted labels (N,)
        """
        if self.svm is None:
            raise ValueError("SVM not trained. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        return self.svm.predict(X_scaled)
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SVM decision function (confidence scores).
        
        Args:
            X: Input features (N x D)
            
        Returns:
            Decision function values (N,)
        """
        if self.svm is None:
            raise ValueError("SVM not trained. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        return self.svm.decision_function(X_scaled)
    
    def compute_metrics(self, 
                       y_true: np.ndarray, 
                       y_pred: np.ndarray,
                       X_scaled: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            X_scaled: Optional scaled features for ROC-AUC calculation
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0)
        }
        
        # Add ROC-AUC if decision function available
        if X_scaled is not None:
            try:
                y_score = self.svm.decision_function(X_scaled)
                metrics['roc_auc'] = roc_auc_score(y_true, y_score)
            except Exception as e:
                logger.warning(f"Could not compute ROC-AUC: {e}")
        
        return metrics
    
    @timing_decorator
    def evaluate(self, 
                X_test: np.ndarray, 
                y_test: np.ndarray,
                save_report: Optional[Path] = None,
                save_curves: Optional[Path] = None) -> Dict[str, float]:
        """
        Comprehensive evaluation on test set with visualization.
        
        Args:
            X_test: Test features (N x D)
            y_test: Test labels (N,)
            save_report: Optional path to save metrics JSON
            save_curves: Optional path to save PR/ROC curves plot
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.svm is None:
            raise ValueError("SVM not trained. Call train() first.")
        
        logger.info("Evaluating on test set...")
        
        # Scale features
        X_test_scaled = self.scaler.transform(X_test)
        
        # Predictions
        y_pred = self.svm.predict(X_test_scaled)
        y_score = self.svm.decision_function(X_test_scaled)
        
        # Compute metrics
        metrics = self.compute_metrics(y_test, y_pred, X_test_scaled)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Classification report
        report = classification_report(y_test, y_pred, target_names=['non_face', 'face'])
        logger.info(f"\nClassification Report:\n{report}")
        
        # Print metrics
        logger.info(f"Test Metrics:")
        for key, value in metrics.items():
            if key != 'confusion_matrix':
                logger.info(f"  {key}: {value:.4f}")
        
        logger.info(f"Confusion Matrix:\n{cm}")
        
        # Save metrics
        if save_report:
            save_report.parent.mkdir(parents=True, exist_ok=True)
            with open(save_report, 'w') as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"Saved metrics to {save_report}")
        
        # Plot curves
        if save_curves:
            self.plot_curves(y_test, y_score, save_path=save_curves)
        
        return metrics
    
    def plot_curves(self, 
                   y_true: np.ndarray, 
                   y_score: np.ndarray,
                   save_path: Optional[Path] = None) -> None:
        """
        Plot ROC and Precision-Recall curves.
        
        Args:
            y_true: Ground truth labels
            y_score: Decision function scores
            save_path: Optional path to save figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = roc_auc_score(y_true, y_score)
        
        axes[0].plot(fpr, tpr, color='blue', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
        axes[0].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('ROC Curve')
        axes[0].legend(loc='lower right')
        axes[0].grid(alpha=0.3)
        
        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        
        axes[1].plot(recall, precision, color='green', lw=2, label='PR Curve')
        axes[1].set_xlabel('Recall')
        axes[1].set_ylabel('Precision')
        axes[1].set_title('Precision-Recall Curve')
        axes[1].legend(loc='lower left')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved curves to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def save_model(self, svm_path: Path, scaler_path: Path) -> None:
        """
        Save trained SVM and scaler to disk.
        
        Args:
            svm_path: Output path for SVM model
            scaler_path: Output path for scaler
        """
        if self.svm is None:
            raise ValueError("No model to save. Train model first.")
        
        svm_path.parent.mkdir(parents=True, exist_ok=True)
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.svm, svm_path)
        joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"Saved SVM to {svm_path}")
        logger.info(f"Saved scaler to {scaler_path}")
    
    def load_model(self, svm_path: Path, scaler_path: Path) -> 'SVMTrainer':
        """
        Load trained SVM and scaler from disk.
        
        Args:
            svm_path: Path to SVM model file
            scaler_path: Path to scaler file
            
        Returns:
            Self (for method chaining)
        """
        self.svm = joblib.load(svm_path)
        self.scaler = joblib.load(scaler_path)
        
        logger.info(f"Loaded SVM from {svm_path}")
        logger.info(f"Loaded scaler from {scaler_path}")
        
        return self
