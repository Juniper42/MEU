import time
import torch
import numpy as np
import torch.nn.functional as F
from torch import optim
from train import get_model, train_model
from logger import get_logger
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


class GraphEraser:
    """GraphEraser using model ensemble on sharded data."""

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.num_shards = args.eraser_num_shards
        self.aggregation = args.eraser_aggregation

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """`num_shards` independent models are trained, each with full base size."""
        from train import get_model as _get_model
        base = trained_model if trained_model is not None else _get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        return ParameterBreakdown(
            'GraphEraser',
            base_params=count_model_parameters(base),
            extra_count=int(getattr(args, 'eraser_num_shards', 1)),
        )
    
    def create_shards(self, data, train_mask, num_shards):
        """Partition training nodes into shards."""
        train_indices = torch.where(train_mask)[0].cpu()
        
        perm = torch.randperm(len(train_indices))
        shuffled_indices = train_indices[perm]
        
        shard_size = len(shuffled_indices) // num_shards
        shards = []
        
        for i in range(num_shards):
            start_idx = i * shard_size
            if i == num_shards - 1:
                end_idx = len(shuffled_indices)
            else:
                end_idx = (i + 1) * shard_size
            
            shard_indices = shuffled_indices[start_idx:end_idx]
            
            shard_mask = torch.zeros_like(train_mask)
            shard_mask[shard_indices] = True
            
            shards.append({
                'mask': shard_mask,
                'indices': shard_indices
            })
        
        return shards
    
    def train_shard_models(self, data, shards, val_mask, test_mask, num_classes, num_features):
        """Train independent model for each shard."""
        shard_models = []
        
        for i, shard in enumerate(shards):
            logger.info(f"Training shard {i+1}/{len(shards)} with {shard['mask'].sum()} nodes...")
            
            model = get_model(self.args.model, num_features, self.args.hidden_dim, num_classes, self.args)
            
            model = train_model(
                model, data, data, val_mask, self.args,
                train_mask=shard['mask']
            )
            
            shard_models.append(model)
        
        return shard_models
    
    def aggregate_predictions(self, shard_models, data, mask=None):
        """Aggregate predictions from shard models."""
        predictions = []
        
        for model in shard_models:
            model.eval()
            with torch.no_grad():
                out = model(data.x, data.edge_index)
                pred = F.softmax(out, dim=1)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        
        if self.aggregation == 'mean':
            aggregated = torch.mean(predictions, dim=0)
        elif self.aggregation == 'max':
            aggregated, _ = torch.max(predictions, dim=0)
        elif self.aggregation == 'min':
            aggregated, _ = torch.min(predictions, dim=0)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")
        
        if mask is not None:
            return aggregated[mask]
        return aggregated
    
    def unlearn(self, original_model, unlearned_data, num_classes, num_features,
               unlearn_nodes=None, unlearn_edges=None):
        """Main GraphEraser unlearning pipeline."""
        start_time = time.time()
        
        data = unlearned_data.to(self.device)
        train_mask = data.train_mask
        val_mask = data.val_mask
        test_mask = data.test_mask
        
        logger.info(f"Starting GraphEraser with {self.num_shards} shards...")
        
        shards = self.create_shards(data, train_mask, self.num_shards)
        shard_models = self.train_shard_models(data, shards, val_mask, test_mask, num_classes, num_features)
        
        unlearned_model = GraphEraserWrapper(shard_models, self.aggregation)
        
        unlearn_time = time.time() - start_time
        logger.info(f"GraphEraser completed in {unlearn_time:.2f}s")
        
        return unlearned_model, unlearn_time


class GraphEraserWrapper:
    """Ensemble wrapper providing single-model interface."""
    
    def __init__(self, shard_models, aggregation='mean'):
        self.shard_models = shard_models
        self.aggregation = aggregation
        if shard_models:
            self.device = next(shard_models[0].parameters()).device
        self.num_features = shard_models[0].num_features if hasattr(shard_models[0], 'num_features') else None
        self.num_classes = shard_models[0].num_classes if hasattr(shard_models[0], 'num_classes') else None
    
    def __call__(self, x, edge_index):
        """Forward pass through ensemble."""
        predictions = []
        
        for model in self.shard_models:
            model.eval()
            with torch.no_grad():
                out = model(x, edge_index)
                predictions.append(out)
        
        predictions = torch.stack(predictions)
        
        if self.aggregation == 'mean':
            return torch.mean(predictions, dim=0)
        elif self.aggregation == 'max':
            return torch.max(predictions, dim=0)[0]
        elif self.aggregation == 'min':
            return torch.min(predictions, dim=0)[0]
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")
    
    def eval(self):
        """Set to evaluation mode."""
        for model in self.shard_models:
            model.eval()
    
    def to(self, device):
        """Move to device."""
        for i, model in enumerate(self.shard_models):
            self.shard_models[i] = model.to(device)
        self.device = device
        return self
