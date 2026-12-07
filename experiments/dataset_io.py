"""Чтение подготовленных таблиц, сопоставление каталогов и кэш энкодера."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from io import BytesIO
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    corpus: dict[int, dict]
    queries: dict[str, dict[int, str]]
    qrels: dict[str, dict[int, dict[int, float]]]


def _api_catalogue(apis):
    corpus = {
        int(row.API_id): {"description": row.description}
        for row in apis.itertuples(index=False)
    }
    if len(corpus) != len(apis):
        raise ValueError('В каталоге повторяются API_id')
    return corpus


def load_api_catalogue(directory):
    """Прочитать только каталог API одной версии описаний."""
    return _api_catalogue(pd.read_parquet(Path(directory) / 'apis.parquet',
                                         columns=['API_id', 'description']))


def load_dataset(directory, splits=("train", "val", "test"), *, git_ref=None, repo_root=None):
    """Загрузить готовые таблицы и сохранить назначенные запросам сплиты.

    Для переноса передайте splits=("test",). Позитивные связи остальных
    сплитов при этом в возвращаемый объект не попадают.
    """
    directory = Path(directory)

    def read_table(name, **kwargs):
        path = directory / (name + ".parquet")
        if git_ref is None:
            return pd.read_parquet(path, **kwargs)
        root = Path(repo_root or Path.cwd()).resolve()
        absolute = path if path.is_absolute() else root / path
        relative = absolute.resolve().relative_to(root).as_posix()
        content = subprocess.check_output(["git", "show", f"{git_ref}:{relative}"], cwd=root)
        return pd.read_parquet(BytesIO(content), **kwargs)

    corpus = _api_catalogue(read_table("apis"))
    requests = read_table("requests")
    requests = requests[requests["split"].isin(splits)]
    request_ids = [int(identifier) for identifier in requests.Request_id]
    interactions = read_table(
        "interactions",
        filters=[("Request_id", "in", request_ids)],
    )
    queries = {
        split: dict(zip(frame.Request_id.map(int), frame.text))
        for split, frame in requests.groupby("split", sort=False)
    }
    positives = {identifier: {} for identifier in request_ids}
    for row in interactions.itertuples(index=False):
        if row.relevance > 0:
            positives[int(row.Request_id)][int(row.API_id)] = float(row.relevance)
    qrels = {
        split: {identifier: positives[identifier] for identifier in partition}
        for split, partition in queries.items()
    }
    return Dataset(corpus, queries, qrels)


def _api_identity(document, *, include_colt=True):
    """Извлечь пару tool_name/api_name из JSON или полного описания COLT."""
    description = document['description']
    try:
        metadata = json.loads(description)
    except ValueError:
        if not include_colt:
            return None
        # У COLT поля имён расположены до свободного текста описания API.
        header, description_marker, _ = description.partition(', api_description:')
        category, tool_marker, names = header.partition(', tool_name:')
        tool, api_marker, api = names.partition(', api_name:')
        if not (category.lstrip().startswith('category_name:') and description_marker
                and tool_marker and api_marker):
            return None
    except TypeError:
        return None
    else:
        if not isinstance(metadata, dict):
            return None
        tool, api = metadata.get('tool_name'), metadata.get('api_name')
    if isinstance(tool, str) and isinstance(api, str) and tool.strip() and api.strip():
        return tool.strip(), api.strip()
    return None


def _unique_index(corpus, key_function):
    groups = defaultdict(list)
    for identifier, document in corpus.items():
        key = key_function(document)
        if key:
            groups[key].append(identifier)
    return {key: identifiers[0] for key, identifiers in groups.items() if len(identifiers) == 1}


def apply_api_mapping(target, mapping):
    """Применить готовое взаимно однозначное соответствие к каталогу и связям."""
    ids = dict(zip(mapping['target_id'], mapping['aligned_id'], strict=True))
    if (len(ids) != len(mapping) or ids.keys() != target.corpus.keys()
            or len(set(ids.values())) != len(ids)):
        raise ValueError('Соответствие должно покрывать все целевые API без коллизий')
    corpus = {ids[key]: document for key, document in target.corpus.items()}
    qrels = {
        split: {
            identifier: {ids[api]: relevance for api, relevance in links.items()}
            for identifier, links in partition.items()
        }
        for split, partition in target.qrels.items()
    }
    return Dataset(corpus, target.queries, qrels)


def build_api_mapping(source_corpus, target_corpus, *, include_colt=True):
    """Сопоставить целевые API с ID исходного каталога.

    Совпадение принимается при однозначном квалифицированном имени или
    точном описании. Конфликтующие свидетельства и повторные соответствия
    получают новые ID. Исходные target_id сохраняются для экспорта.
    include_colt разрешает извлекать имена из полного текста COLT.
    """
    identities = _unique_index(source_corpus, lambda doc: _api_identity(doc, include_colt=include_colt))
    descriptions = _unique_index(source_corpus, lambda doc: doc["description"])
    proposals = {}
    for identifier, document in target_corpus.items():
        by_identity = identities.get(_api_identity(document, include_colt=include_colt))
        by_description = descriptions.get(document["description"])
        candidates = {value for value in (by_identity, by_description) if value is not None}
        if len(candidates) == 1:
            proposals[identifier] = (candidates.pop(), "identity" if by_identity is not None else "description")
    counts = Counter(value[0] for value in proposals.values())
    next_id = max(source_corpus, default=-1) + 1
    rows = []
    for identifier in sorted(target_corpus):
        proposal = proposals.get(identifier)
        if proposal is not None and counts[proposal[0]] == 1:
            aligned, method = proposal
        else:
            aligned, method = next_id, "unmatched"
            next_id += 1
        rows.append(dict(target_id=identifier, aligned_id=aligned, method=method))
    return pd.DataFrame(rows, columns=['target_id', 'aligned_id', 'method'])


def align_target(source, target):
    """Перенести целевые API по совпадениям JSON-имён и полного описания."""
    mapping = build_api_mapping(source.corpus, target.corpus, include_colt=False)
    return apply_api_mapping(target, mapping), mapping


class CachedEncoder:
    """Кэш по полному тексту для одного фиксированного энкодера.

    Префикс запроса добавляет вызывающий ранжировщик. Различные инструкции
    формируют различные ключи. Возвращаемые массивы можно изменять безопасно.
    """

    def __init__(self, encoder, batch_size=32):
        self._encoder = encoder
        self._load_encoder = None
        self._cache_dir = None
        self._cache_rows = {}
        self._cache_mtime = None
        self._loaded_shards = set()
        self.batch_size = batch_size
        self.cache = {}
        self.dimension = 0

    @property
    def encoder(self):
        if self._encoder is None and self._load_encoder is not None:
            self._encoder = self._load_encoder()
        return self._encoder

    @encoder.setter
    def encoder(self, encoder):
        self._encoder = encoder

    @staticmethod
    def checkpoint_key(path):
        """Учесть содержимое файлов весов, токенизатора и настроек модели."""
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(root)
        digest = hashlib.sha256()
        for file in sorted(root.rglob('*')):
            relative = file.relative_to(root)
            if not file.is_file() or {'.cache', '.git'}.intersection(relative.parts):
                continue
            with file.open('rb') as source:
                digest.update(relative.as_posix().encode('utf-8', 'surrogatepass'))
                digest.update(b'\0')
                digest.update(hashlib.file_digest(source, 'sha256').digest())
        return digest.hexdigest()

    @classmethod
    def from_local(cls, path, device="cpu", batch_size=32, max_length=512, *,
                   cache_dir=None, checkpoint_key=None):
        path = Path(path).resolve()

        def load_encoder():
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(str(path), device=device, local_files_only=True)
            encoder.max_seq_length = max_length
            return encoder

        cached = cls(None, batch_size=batch_size)
        cached._load_encoder = load_encoder
        if cache_dir is not None:
            import torch

            if hasattr(torch.backends, 'fp32_precision'):
                precision = (torch.backends.fp32_precision, torch.backends.cuda.matmul.fp32_precision,
                             getattr(getattr(torch.backends.mkldnn, 'matmul', None), 'fp32_precision', None))
            else:
                precision = torch.get_float32_matmul_precision()
            identity = (2, checkpoint_key or cls.checkpoint_key(path), max_length, str(device),
                        str(torch.get_default_dtype()), precision,
                        *(version(name) for name in ('sentence-transformers', 'transformers', 'torch')))
            namespace = hashlib.sha256(json.dumps(identity).encode('utf-8')).hexdigest()
            cached._cache_dir = Path(cache_dir) / namespace
        return cached

    def _check_vectors(self, texts, vectors):
        if (vectors.ndim != 2 or len(vectors) != len(texts) or vectors.shape[1] == 0
                or (self.dimension and vectors.shape[1] != self.dimension)
                or not np.isfinite(vectors).all()):
            raise ValueError('Энкодер вернул некорректные векторы')

    def _remember(self, texts, vectors):
        self.dimension = vectors.shape[1]
        self.cache.update(zip(texts, vectors.copy()))

    def _encode_batch(self, texts, size):
        options = {} if self._load_encoder is None else {'batch_size': size, 'show_progress_bar': False}
        vectors = np.asarray(self.encoder.encode(texts, **options), dtype=np.float32)
        self._check_vectors(texts, vectors)
        return vectors

    def _read_shards(self):
        mtime = self._cache_dir.stat().st_mtime_ns
        if mtime == self._cache_mtime:
            return
        for path in sorted(self._cache_dir.glob('*.npz')):
            if path.name in self._loaded_shards:
                continue
            with np.load(path, allow_pickle=False) as shard:
                keys, vectors = shard['keys'], shard['vectors']
            if keys.ndim != 1 or not len(keys) or keys.dtype != np.dtype('V32'):
                raise ValueError(f'Некорректные ключи кэша эмбеддингов в {path}')
            if vectors.dtype != np.dtype('float32'):
                raise ValueError(f'Некорректный тип эмбеддингов в {path}')
            self._check_vectors(keys, vectors)
            self.dimension = vectors.shape[1]
            self._cache_rows.update((key.tobytes(), vector) for key, vector in zip(keys, vectors, strict=True))
            self._loaded_shards.add(path.name)
        self._cache_mtime = mtime

    def _fill_disk_cache(self, missing, size):
        from fcntl import LOCK_EX, flock

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        keys = {hashlib.sha256(text.encode('utf-8', 'surrogatepass')).digest(): text for text in missing}
        with (self._cache_dir / '.lock').open('ab') as lock:
            # Повторное чтение под блокировкой исключает двойное кодирование между ядрами.
            flock(lock, LOCK_EX)
            self._read_shards()
            self.cache.update((text, self._cache_rows[key])
                              for key, text in keys.items() if key in self._cache_rows)
            pending = {key: text for key, text in keys.items() if text not in self.cache}
            if not pending:
                return
            texts = list(pending.values())
            blocks = [self._encode_batch(texts[start:start + size], size)
                      for start in range(0, len(texts), size)]
            vectors = np.concatenate(blocks)
            self._check_vectors(texts, vectors)
            shard = self._cache_dir / uuid4().hex
            temporary = shard.with_suffix('.tmp')
            with temporary.open('xb') as target:
                np.savez(target, keys=np.asarray(list(pending), dtype='V32'), vectors=vectors)
            published = temporary.rename(shard.with_suffix('.npz'))
            self._loaded_shards.add(published.name)
            self._cache_mtime = self._cache_dir.stat().st_mtime_ns
            self.dimension = vectors.shape[1]
            self._cache_rows.update(zip(pending, vectors, strict=True))
            self.cache.update(zip(texts, vectors, strict=True))

    def encode(self, texts, *, batch_size=None):
        size = self.batch_size if batch_size is None else batch_size
        if type(size) is not int or size < 1:
            raise ValueError('Размер батча должен быть положительным целым')
        texts = list(texts)
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        if missing and self._cache_dir is not None:
            self._fill_disk_cache(missing, size)
        else:
            for start in range(0, len(missing), size):
                batch = missing[start:start + size]
                self._remember(batch, self._encode_batch(batch, size))
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.stack([self.cache[text] for text in texts])
