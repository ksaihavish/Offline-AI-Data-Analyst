from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.operations.op_correlation import CorrelationOperation
from backend.operations.op_count import CountOperation
from backend.operations.op_distribution import DistributionOperation
from backend.operations.op_filter_rows import FilterRowsOperation
from backend.operations.op_group_agg import GroupAggOperation
from backend.operations.op_mean import MeanOperation
from backend.operations.op_median import MedianOperation
from backend.operations.op_min_max import MinMaxOperation
from backend.operations.op_outliers_iqr import OutliersIQROperation
from backend.operations.op_pct_change import PctChangeOperation
from backend.operations.op_sum import SumOperation
from backend.operations.op_time_resample import TimeResampleOperation
from backend.operations.op_top_n import TopNOperation

_REGISTRY: dict[OperationType, BaseOperation] = {
    OperationType.SUM: SumOperation(),
    OperationType.MEAN: MeanOperation(),
    OperationType.MEDIAN: MedianOperation(),
    OperationType.COUNT: CountOperation(),
    OperationType.MIN_MAX: MinMaxOperation(),
    OperationType.GROUP_AGG: GroupAggOperation(),
    OperationType.FILTER_ROWS: FilterRowsOperation(),
    OperationType.TOP_N: TopNOperation(),
    OperationType.TIME_RESAMPLE: TimeResampleOperation(),
    OperationType.PCT_CHANGE: PctChangeOperation(),
    OperationType.CORRELATION: CorrelationOperation(),
    OperationType.OUTLIERS_IQR: OutliersIQROperation(),
    OperationType.DISTRIBUTION: DistributionOperation(),
}


def get_operation(op_type: OperationType) -> BaseOperation:
    """Retrieve the operation implementation for the given type."""
    if op_type not in _REGISTRY:
        raise ValueError(f"Unsupported operation type: {op_type}")
    return _REGISTRY[op_type]
