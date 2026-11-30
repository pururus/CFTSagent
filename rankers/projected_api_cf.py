"""CF с обучаемой проекцией эмбеддингов описаний API."""

from .family_query_knn_cf import FamilyQueryKNNCFRanker
from .query_knn_cf import QueryKNNCFRanker


class ProjectedAPIQueryKNNCFRanker(QueryKNNCFRanker):
    """Латентные факторы train-запросов и линейный проектор API."""

    variant = 'query_projected_api'
    project_api = True


class ProjectedAPIFamilyCFRanker(FamilyQueryKNNCFRanker):
    """Латентные факторы семейств train-запросов и линейный проектор API."""

    variant = 'family_projected_api'
    project_api = True
