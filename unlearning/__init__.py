from .Retrain import Retrain
from .GNNDelete import GNNDelete
from .GraphEraser import GraphEraser
from .GIF import GIF
from .IDEA import IDEA
from .ETR import ETR
from .MEGU import MEGU
from .TCGU import TCGU
from .MEU import MEU, MEUGNNModel

__all__ = [
    'Retrain',
    'GNNDelete',
    'GraphEraser',
    'GIF',
    'IDEA',
    'ETR',
    'MEGU',
    'TCGU',
    'MEU',
    'MEUGNNModel',
]


def compute_adjusted_parameters(method_name, args, *, num_features, num_classes, trained_model=None):
    registry = {
        'Retrain': Retrain,
        'GraphEraser': GraphEraser,
        'GNNDelete': GNNDelete,
        'GIF': GIF,
        'IDEA': IDEA,
        'ETR': ETR,
        'MEGU': MEGU,
        'TCGU': TCGU,
        'MEU': MEU,
    }
    cls = registry.get(method_name)
    if cls is None:
        raise ValueError(f"Unsupported unlearning method: {method_name}")
    return cls.count_adjusted_parameters(
        args,
        num_features=num_features,
        num_classes=num_classes,
        trained_model=trained_model,
    )
