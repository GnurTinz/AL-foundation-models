"""Registry of all supported Active Learning query methods."""

from enum import Enum

from ALFM.src.query_strategies.alfamix import AlfaMix
from ALFM.src.query_strategies.badge import BADGE
from ALFM.src.query_strategies.bald import BALD
from ALFM.src.query_strategies.coreset import Coreset
from ALFM.src.query_strategies.dropout import Dropout
from ALFM.src.query_strategies.dropquery_csq import DropQueryCQ
from ALFM.src.query_strategies.dropquery_csq import DropQueryCSQClean
from ALFM.src.query_strategies.dropquery_csq import DropQueryCSQMean
from ALFM.src.query_strategies.dropquery_csq import DropQueryCSQMeanFixedAlpha
from ALFM.src.query_strategies.dropquery_csq import DropQueryCostCSQMean
from ALFM.src.query_strategies.entropy import Entropy
from ALFM.src.query_strategies.margins import Margins
from ALFM.src.query_strategies.powerbald import PowerBALD
from ALFM.src.query_strategies.probcover import ProbCover
from ALFM.src.query_strategies.random import Random
from ALFM.src.query_strategies.typiclust import Typiclust
from ALFM.src.query_strategies.uncertainty import Uncertainty


class QueryType(Enum):
    """Enum of supported Active Learning query methods."""

    random = Random
    uncertainty = Uncertainty
    entropy = Entropy
    margins = Margins
    coreset = Coreset
    bald = BALD
    powerbald = PowerBALD
    badge = BADGE
    probcover = ProbCover
    alfamix = AlfaMix
    typiclust = Typiclust
    dropout = Dropout
    dropquery_csq_mean = DropQueryCSQMean
    dropquery_cq = DropQueryCQ
    dropquery_csq_clean = DropQueryCSQClean
    dropquery_csq_mean_fixed_alpha = DropQueryCSQMeanFixedAlpha
    dropquery_cost_csq_mean = DropQueryCostCSQMean


METHOD_NAME_ALIASES = {
    "dropquery+csq_mean": "dropquery_csq_mean",
    "dropquery+cq": "dropquery_cq",
    "dropquery+csq_clean": "dropquery_csq_clean",
    "dropquery+csq_mean_fixed_alpha": "dropquery_csq_mean_fixed_alpha",
    "dropquery_cost+csq_mean": "dropquery_cost_csq_mean",
}


def resolve_query_type(name: str) -> QueryType:
    """Resolve either enum identifier or canonical `method+query` alias."""
    canonical = METHOD_NAME_ALIASES.get(name, name)
    return QueryType[canonical]
