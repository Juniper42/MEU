import time
from train import get_model, train_model
from logger import get_logger
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


class Retrain:
    """Retrain from scratch on remaining data (gold standard baseline)."""

    def __init__(self, args, device):
        self.args = args
        self.device = device

    def unlearn(self, original_model, unlearned_data, num_classes, num_features,
                unlearn_nodes=None, unlearn_edges=None):
        """Retrain model on unlearned data."""
        logger.info("Starting retraining...")
        start_time = time.time()

        unlearned_model = get_model(
            self.args.model, num_features, self.args.hidden_dim, num_classes, self.args
        )

        unlearned_model = train_model(
            unlearned_model, unlearned_data, unlearned_data, unlearned_data.test_mask, self.args
        )

        unlearn_time = time.time() - start_time
        logger.info(f"Retraining completed in {unlearn_time:.2f}s")

        return unlearned_model, unlearn_time

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """All base-model parameters are tuned (trained from scratch)."""
        from train import get_model as _get_model
        base = trained_model if trained_model is not None else _get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        return ParameterBreakdown('Retrain', base_params=count_model_parameters(base))
