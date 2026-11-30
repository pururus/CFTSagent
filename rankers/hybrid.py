"""Взвешенная сумма оценок ранжировщиков на одном каталоге API."""

from copy import copy
import json
import math
from numbers import Real
from pathlib import Path

from .base_ranker import BaseRanker, Corpus, ModelPath, Qrels, Queries


class HybridRanker(BaseRanker):
    """Обучить заданные классы ранжировщиков и сложить их оценки с весами.

    Масштаб оценок задают сами ранжировщики. Для загрузки передайте те же
    классы в том же порядке и нужные параметры конструкторов.
    """

    def __init__(self, ranker_classes: list[type[BaseRanker]], weights: list[float], *,
                 ranker_configs: list[dict] | None = None) -> None:
        if not ranker_classes or any(not isinstance(cls, type) or not issubclass(cls, BaseRanker)
                                      for cls in ranker_classes):
            raise ValueError('Нужны классы ранжировщиков BaseRanker')
        self.ranker_classes = tuple(ranker_classes)
        self.weights = self._validate_weights(weights)
        if ranker_configs is None:
            ranker_configs = [{} for _ in self.ranker_classes]
        if len(ranker_configs) != len(self.ranker_classes):
            raise ValueError('Нужна одна конфигурация на ранжировщик')
        self.ranker_configs = tuple(dict(config) for config in ranker_configs)
        self.rankers = None

    def _validate_weights(self, weights):
        if (len(weights) != len(self.ranker_classes)
                or any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or w < 0
                       for w in weights)
                or not any(weights)):
            raise ValueError('Нужен конечный неотрицательный вес на каждый ранжировщик и хотя бы один положительный')
        return tuple(map(float, weights))

    @classmethod
    def from_fitted(cls, rankers: list[BaseRanker], weights: list[float]) -> 'HybridRanker':
        """Использовать обученные компоненты с уже подготовленным каталогом."""
        model = cls([type(ranker) for ranker in rankers], weights)
        model.rankers = tuple(rankers)
        return model

    def _components(self):
        if self.rankers is None:
            raise RuntimeError('Модель не подготовлена')
        return self.rankers

    def fit(self, corpus: Corpus, train_qrels: Qrels, *, train_queries: Queries | None = None) -> None:
        rankers = []
        for cls, config in zip(self.ranker_classes, self.ranker_configs, strict=True):
            model = cls(**config)
            model.fit(corpus, train_qrels, train_queries=train_queries)
            rankers.append(model)
        self.rankers = tuple(rankers)

    def prepare_candidates(self, corpus: Corpus) -> None:
        rankers = tuple(copy(ranker) for ranker in self._components())
        for ranker in rankers:
            ranker.prepare_candidates(corpus)
        self.rankers = rankers

    def score_candidates(self, query: str) -> dict[int, float]:
        combined = None
        for ranker, weight in zip(self._components(), self.weights, strict=True):
            if weight == 0:
                continue
            scores = ranker.score_candidates(query)
            if combined is None:
                combined = {api: weight * score for api, score in scores.items()}
            else:
                if scores.keys() != combined.keys():
                    raise ValueError('Компоненты гибрида должны оценивать один набор API')
                for api, score in scores.items():
                    combined[api] += weight * score
        if not all(map(math.isfinite, combined.values())):
            raise ValueError('Оценки гибрида должны быть конечными')
        return combined

    def predict(self, query: str, top_k: int) -> list[int]:
        self._components()
        if type(top_k) is not int or top_k < 0:
            raise ValueError('Недопустимый top_k')
        if top_k == 0:
            return []
        scores = self.score_candidates(query)
        return sorted(scores, key=lambda api: (-scores[api], api))[:top_k]

    def _class_names(self):
        return [f'{cls.__module__}.{cls.__qualname__}' for cls in self.ranker_classes]

    def save(self, path: ModelPath) -> None:
        rankers = self._components()
        path = Path(path)
        path.mkdir()
        for index, ranker in enumerate(rankers):
            ranker.save(path / str(index))
        metadata = {'version': 1, 'type': 'hybrid', 'classes': self._class_names(), 'weights': self.weights}
        (path / 'model.json').write_text(json.dumps(metadata, allow_nan=False), encoding='utf-8')

    def load(self, path: ModelPath) -> None:
        path = Path(path)
        try:
            metadata = json.loads((path / 'model.json').read_text(encoding='utf-8'))
            if (metadata['version'] != 1 or metadata['type'] != 'hybrid'
                    or metadata['classes'] != self._class_names()):
                raise ValueError('Несовместимый артефакт гибрида или порядок классов')
            weights = self._validate_weights(metadata['weights'])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError('Неверный формат гибрида') from exc
        rankers = []
        for index, (cls, config) in enumerate(zip(self.ranker_classes, self.ranker_configs, strict=True)):
            model = cls(**config)
            model.load(path / str(index))
            rankers.append(model)
        self.weights, self.rankers = weights, tuple(rankers)
