"""Dataset routes: register a file, list datasets, fetch a profile."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, UploadFile

from backend.api.deps import get_services
from backend.api.errors import BadRequestError, NotFoundError, UnsupportedMediaError
from backend.api.schemas import (
    DatasetInfo,
    DatasetListResponse,
    RegisterByPathRequest,
)
from backend.api.store import DatasetRecord
from backend.config.constants import MAX_UPLOAD_SIZE_MB, SUPPORTED_FILE_EXTENSIONS
from backend.models.profile import DatasetProfile
from backend.services.container import AppServices
from backend.storage.exceptions import (
    CorruptFileError,
    DatasetNotFoundError,
    UnsupportedFormatError,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

_MAX_UPLOAD_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024


def _sheet_of(dataset_id: str) -> str | None:
    # Repository ids are "<content_hash>" or "<content_hash>_<sheet>"; the hash
    # is hex, so the first underscore separates the optional sheet name.
    return dataset_id.split("_", 1)[1] if "_" in dataset_id else None


def _register(services: AppServices, path: Path, display_name: str) -> list[DatasetInfo]:
    try:
        dataset_ids = services.repository.load(path)
    except DatasetNotFoundError as exc:
        raise NotFoundError(str(exc)) from exc
    except UnsupportedFormatError as exc:
        raise UnsupportedMediaError(str(exc)) from exc
    except CorruptFileError as exc:
        raise BadRequestError(str(exc)) from exc

    infos: list[DatasetInfo] = []
    for dataset_id in dataset_ids:
        df = services.repository.get_dataframe(dataset_id)
        profile: DatasetProfile = services.profiler.profile(dataset_id, df)
        sheet = _sheet_of(dataset_id)
        services.store.put_dataset(
            DatasetRecord(dataset_id=dataset_id, name=display_name, sheet=sheet, profile=profile)
        )
        infos.append(
            DatasetInfo(
                id=dataset_id,
                name=display_name,
                sheet=sheet,
                row_count=profile.row_count,
                column_count=profile.column_count,
            )
        )
    return infos


@router.post("", response_model=DatasetListResponse, status_code=201)
async def register_upload(
    file: UploadFile, services: AppServices = Depends(get_services)
) -> DatasetListResponse:
    """Register an uploaded file (saved into the dataset dir, then profiled)."""
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_FILE_EXTENSIONS:
        raise UnsupportedMediaError(f"Unsupported file type: '{suffix or filename}'.")

    contents = await file.read()
    if len(contents) > _MAX_UPLOAD_BYTES:
        raise BadRequestError(f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB limit.")
    if not contents:
        raise BadRequestError("Uploaded file is empty.")

    dest = services.settings.dataset_dir / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(contents)

    return DatasetListResponse(datasets=_register(services, dest, filename))


@router.post("/by-path", response_model=DatasetListResponse, status_code=201)
async def register_by_path(
    body: RegisterByPathRequest, services: AppServices = Depends(get_services)
) -> DatasetListResponse:
    """Register a file already present on the server (sample dataset, tests)."""
    path = Path(body.path)
    if not path.is_file():
        raise NotFoundError(f"File not found: {body.path}")
    return DatasetListResponse(datasets=_register(services, path, path.name))


@router.post("/sample", response_model=DatasetListResponse, status_code=201)
async def register_sample(services: AppServices = Depends(get_services)) -> DatasetListResponse:
    """Register a small bundled sample dataset (the empty-state one-click path)."""
    import polars as pl

    dest = services.settings.dataset_dir / "sample_sales.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        # Deterministic, tiny, and self-contained — no generator dependency.
        regions = ["North", "South", "East", "West"]
        products = ["Widget", "Gadget", "Gizmo", "Doohickey"]
        rows = [
            {
                "date": f"2024-{(i % 12) + 1:02d}-01",
                "region": regions[i % len(regions)],
                "product": products[i % len(products)],
                "units": (i * 7) % 200 + 5,
                "revenue": round(((i * 7) % 200 + 5) * (30 + (i % 11) * 3.5), 2),
            }
            for i in range(120)
        ]
        pl.DataFrame(rows).write_csv(dest)
    return DatasetListResponse(datasets=_register(services, dest, "sample_sales.csv"))


@router.get("", response_model=DatasetListResponse)
async def list_datasets(services: AppServices = Depends(get_services)) -> DatasetListResponse:
    records = services.store.list_datasets()
    return DatasetListResponse(
        datasets=[
            DatasetInfo(
                id=r.dataset_id,
                name=r.name,
                sheet=r.sheet,
                row_count=r.profile.row_count,
                column_count=r.profile.column_count,
            )
            for r in records
        ]
    )


@router.get("/{dataset_id}/profile", response_model=DatasetProfile)
async def get_profile(
    dataset_id: str, services: AppServices = Depends(get_services)
) -> DatasetProfile:
    record = services.store.get_dataset(dataset_id)
    if record is None:
        raise NotFoundError(f"Dataset '{dataset_id}' is not registered.")
    return record.profile
