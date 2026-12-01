"""Сохранение версий описаний API из готовых таблиц в processed/."""

import json
from pathlib import Path
import re
from shutil import copyfile
import sys

import pandas as pd


FIELDS = ("category_name", "tool_name", "api_name", "api_description")
# ToolLens и ToolBench G2/G3 хранят поля в одной строке в фиксированном порядке.
COLT_DESCRIPTION = re.compile(
    r"category_name:(?P<category_name>.*?), tool_name:(?P<tool_name>.*?), "
    r"api_name:(?P<api_name>.*?), api_description:(?P<api_description>.*)",
    re.DOTALL,
)


def parse_description(text):
    if text.startswith("{"):  # ToolBench G1
        doc = json.loads(text)
        fields = {key: doc[key] for key in FIELDS}
        schema = doc.get("template_response")
    else:
        prefix, separator, params = text.partition(", required_params:")
        match = COLT_DESCRIPTION.fullmatch(prefix)
        if not separator or match is None or ", return_schema:" not in params:
            raise ValueError("Не удалось разобрать поля описания API")
        fields = match.groupdict()
        schema = json.loads(params.rsplit(", return_schema:", 1)[1])

    if schema in ("", {}, []) or (isinstance(schema, str) and not schema.strip()):
        schema = None
    return fields, schema


def save_versions(processed, group=""):
    source = processed / group
    apis = pd.read_parquet(source / "apis.parquet")
    short_texts = []
    schema_texts = []
    with_schema = 0
    for api_id, text in apis[["API_id", "description"]].itertuples(index=False, name=None):
        try:
            fields, schema = parse_description(text)
        except (KeyError, ValueError) as error:
            raise ValueError(f"{source}, API_id={api_id}: {error}") from error
        short_texts.append(json.dumps(fields, ensure_ascii=False))
        schema_texts.append(json.dumps({**fields, "return_schema": schema}, ensure_ascii=False))
        with_schema += schema is not None

    for version, descriptions in [("full", None), ("4_fields", short_texts),
                                  ("4_fields_with_schema", schema_texts)]:
        folder = processed / version / group
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ["requests.parquet", "interactions.parquet"]:
            copyfile(source / filename, folder / filename)
        if (source / "id_maps").is_dir():
            (folder / "id_maps").mkdir(exist_ok=True)
            for path in (source / "id_maps").glob("*.parquet"):
                copyfile(path, folder / "id_maps" / path.name)
        if descriptions is None:
            copyfile(source / "apis.parquet", folder / "apis.parquet")
        else:
            apis.assign(description=descriptions).to_parquet(folder / "apis.parquet", index=False)

    print(f"{group or processed.resolve().parent.name}: {len(apis)} API, "
          f"непустая схема ответа у {with_schema}")


if __name__ == "__main__":
    for group in sys.argv[1:] or [""]:
        save_versions(Path("processed"), group)
