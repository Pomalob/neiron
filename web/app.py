"""Локальный веб-интерфейс MVP трёх проектов (FastAPI + Vue 3).

    uvicorn web.app:app --reload --port 8000

Страница: http://127.0.0.1:8000
"""

from __future__ import annotations

import io
import json
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from common.logging_setup import setup_warning_log
from common.paths import DATA_INTERIM, REPORTS, ensure

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Нейронные сети — MVP", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def no_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


setup_warning_log()

_pressure: dict[str | None, object] = {}
_nomenclature = None
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def pressure_service(directory: str | None = None):
    key = directory or None
    if key not in _pressure:
        from pressure.src.serve import PressureService

        _pressure[key] = PressureService(directory=key)
    return _pressure[key]


def nomenclature_service():
    global _nomenclature
    if _nomenclature is None:
        from nomenclature.src.serve import NomenclatureService

        _nomenclature = NomenclatureService()
    return _nomenclature


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


# ---------- прогноз давления ----------


class PressureRequest(BaseModel):
    station: str
    date: str
    # ФТ-1/ФТ-9: директория с CSV-файлами КС. Если не указана — кэш репозитория.
    directory: str | None = None


@app.get("/api/pressure/stations")
def pressure_stations(directory: str | None = None) -> dict:
    svc = pressure_service(directory)
    return {"stations": svc.stations()}


@app.get("/api/pressure/dates")
def pressure_dates(station: str, directory: str | None = None) -> dict:
    return {"dates": pressure_service(directory).dates(station)}


@app.post("/api/pressure/predict")
def pressure_predict(req: PressureRequest) -> dict:
    try:
        svc = pressure_service(req.directory)
        rows = svc.predict(req.station, req.date)
        history = svc.history(req.station, req.date)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "station": req.station,
        "date": req.date,
        "rows": rows,
        "history": history,
        "download": f"/api/pressure/download/{req.station}/{req.date}",
    }


@app.get("/api/pressure/download/{station}/{date}")
def pressure_download(station: str, date: str, directory: str | None = None) -> FileResponse:
    """CSV формата ФТ-6: станция, дата/время, P_in, P_out, статус."""
    try:
        rows = pressure_service(directory).predict(station, date)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    df = pd.DataFrame(
        {
            "station": station,
            "datetime": [r["target_time"] for r in rows],
            "P_in": [r["P_in"] for r in rows],
            "P_out": [r["P_out"] for r in rows],
            # ФТ-6/ФТ-14: error, если прогноз по строке не построен
            "status": [r["status"] for r in rows],
        }
    )
    ensure(REPORTS)
    out = REPORTS / f"web_pressure_{station}_{date}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return FileResponse(
        out,
        filename=f"pressure_{station}_{date}.csv",
        media_type="text/csv",
    )


# ---------- номенклатуры ----------


def _read_queries(data: bytes, filename: str) -> pd.DataFrame:
    """ФТ-1: XLSX (записи в первом столбце), CSV или TXT (по одной на строку)."""
    suffix = Path(filename).suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        book = pd.read_excel(io.BytesIO(data), sheet_name=None)
        frames = []
        for _, df in book.items():
            cols = {str(c).strip().lstrip("\ufeff").lower(): c for c in df.columns}
            q = next((cols[k] for k in ("запрос", "query", "наименование") if k in cols), None)
            if q is None:
                # ФТ-1: записи в первом столбце, заголовок может отсутствовать
                q = df.columns[0] if len(df.columns) else None
            if q is None:
                continue
            s = next((cols[k] for k in ("лист", "sheet", "группа") if k in cols), None)
            part = pd.DataFrame({"query": df[q].astype(str)})
            part["sheet"] = df[s].astype(str) if s is not None else "НГП"
            frames.append(part)
        if not frames:
            raise ValueError("не найден столбец с позициями запроса")
        return pd.concat(frames, ignore_index=True).dropna(subset=["query"])
    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(data), sep=None, engine="python")
        cols = {str(c).strip().lstrip("\ufeff").lower(): c for c in df.columns}
        q = next((cols[k] for k in ("запрос", "query", "наименование") if k in cols), None)
        if q is None:
            q = df.columns[0]
        s = next((cols[k] for k in ("лист", "sheet", "группа") if k in cols), None)
        return pd.DataFrame({"query": df[q].astype(str), "sheet": df[s].astype(str) if s is not None else "НГП"})
    if suffix == ".txt":
        lines = [x.strip() for x in data.decode("utf-8-sig", errors="replace").splitlines() if x.strip()]
        return pd.DataFrame({"query": lines, "sheet": "НГП"})
    raise ValueError("поддерживаются .xlsx, .xlsm, .csv и .txt")


@app.post("/api/nomenclature/match")
async def nomenclature_match(
    file: UploadFile | None = File(None),
    query: str | None = Form(None),
) -> dict:
    started = time.time()
    try:
        if query and query.strip():
            df = pd.DataFrame({"query": [query.strip()], "sheet": ["НГП"]})
        elif file is not None:
            data = await file.read()
            df = _read_queries(data, file.filename or "upload.xlsx")
        else:
            raise ValueError("загрузите файл или введите название трубы")
        result = nomenclature_service().match(df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed = round(time.time() - started, 2)
    job = uuid.uuid4().hex[:12]
    ensure(REPORTS)
    out = REPORTS / f"web_nomenclature_{job}.csv"
    out_xlsx = REPORTS / f"web_nomenclature_{job}.xlsx"
    result.to_csv(out, index=False, encoding="utf-8-sig")
    result.to_excel(out_xlsx, index=False)
    with _lock:
        _jobs[job] = {
            "kind": "nomenclature",
            "path": str(out),
            "path_xlsx": str(out_xlsx),
            "rows": result.where(pd.notna(result), None).to_dict(orient="records"),
            "created": time.time(),
        }
    return {
        "job": job,
        "rows": result.where(pd.notna(result), None).to_dict(orient="records"),
        "seconds": elapsed,
        "download": f"/api/nomenclature/download/{job}",
        "download_xlsx": f"/api/nomenclature/download/{job}/xlsx",
    }


@app.get("/api/nomenclature/download/{job}")
def nomenclature_download(job: str) -> FileResponse:
    rec = _jobs.get(job)
    if not rec or rec["kind"] != "nomenclature":
        raise HTTPException(404, "результат не найден")
    return FileResponse(rec["path"], filename=Path(rec["path"]).name, media_type="text/csv")


@app.get("/api/nomenclature/download/{job}/xlsx")
def nomenclature_download_xlsx(job: str) -> FileResponse:
    rec = _jobs.get(job)
    if not rec or rec["kind"] != "nomenclature":
        raise HTTPException(404, "результат не найден")
    return FileResponse(
        rec["path_xlsx"],
        filename=Path(rec["path_xlsx"]).name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


class CorrectionRequest(BaseModel):
    job: str
    query: str
    sheet: str = "НГП"
    chosen: str | None = None
    original_top1: str | None = None
    candidates: list[str | None] = []


@app.post("/api/nomenclature/correct")
def nomenclature_correct(req: CorrectionRequest) -> dict:
    """ФТ-9/ФТ-10: ручное исправление и журнал в CSV/JSON."""
    rec = _jobs.get(req.job)
    if not rec or rec["kind"] != "nomenclature":
        raise HTTPException(404, "результат не найден")
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "job": req.job,
        "query": req.query,
        "sheet": req.sheet,
        "original_top1": req.original_top1,
        "chosen": req.chosen,
        "candidates": [c for c in req.candidates if c],
    }
    journal = DATA_INTERIM / "nomenclature_corrections.jsonl"
    ensure(DATA_INTERIM)
    with journal.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"saved": True, "journal": str(journal)}


# ---------- маркировка ----------


class OcrRequest(BaseModel):
    directory: str
    engine: str = "paddleocr_mobile"   # НФТ-5: только mobile укладывается в 3 с
    limit: int | None = None
    flip: bool = False                 # ФТ-3: пробовать перевёрнутый кадр


def _ocr_worker(job: str, req: OcrRequest) -> None:
    from ocr.src.run import process_directory

    def progress(done: int, total: int, name: str) -> None:
        with _lock:
            _jobs[job].update({"done": done, "total": total, "current": name})

    try:
        timings: list[float] = []
        rows = process_directory(
            req.directory, req.engine, progress=progress, limit=req.limit,
            flip=req.flip, timings=timings,
        )
        out = REPORTS / f"web_ocr_{job}.json"
        ensure(REPORTS)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        # время обработки вынесено отдельно, чтобы JSON был идентичным при повторе (КП-9)
        (REPORTS / f"web_ocr_{job}.timings.json").write_text(
            json.dumps({"engine": req.engine, "seconds": timings}, ensure_ascii=False), encoding="utf-8"
        )
        with _lock:
            _jobs[job].update({"state": "done", "rows": rows, "path": str(out), "seconds": timings})
    except Exception as exc:
        with _lock:
            _jobs[job].update({"state": "error", "error": f"{type(exc).__name__}: {exc}"})


@app.post("/api/ocr/run")
def ocr_run(req: OcrRequest) -> dict:
    if not Path(req.directory).exists():
        raise HTTPException(400, "директория не найдена")
    job = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job] = {"kind": "ocr", "state": "running", "done": 0, "total": 0, "created": time.time()}
    threading.Thread(target=_ocr_worker, args=(job, req), daemon=True).start()
    return {"job": job}


@app.post("/api/ocr/upload")
async def ocr_upload(
    file: UploadFile = File(...),
    engine: str = Form("paddleocr_mobile"),
    flip: bool = Form(False),
) -> dict:
    """Распознать один загруженный кадр (демо на защите)."""
    data = await file.read()
    if not data:
        raise HTTPException(400, "пустой файл")
    job = uuid.uuid4().hex[:12]
    folder = DATA_INTERIM / "ocr_upload" / job
    ensure(folder)
    name = Path(file.filename or "photo.jpg").name
    (folder / name).write_bytes(data)
    req = OcrRequest(directory=str(folder), engine=engine, limit=1, flip=flip)
    with _lock:
        _jobs[job] = {"kind": "ocr", "state": "running", "done": 0, "total": 0, "created": time.time()}
    threading.Thread(target=_ocr_worker, args=(job, req), daemon=True).start()
    return {"job": job}


@app.get("/api/ocr/status/{job}")
def ocr_status(job: str) -> dict:
    rec = _jobs.get(job)
    if not rec or rec["kind"] != "ocr":
        raise HTTPException(404, "задача не найдена")
    return {k: rec.get(k) for k in ("state", "done", "total", "current", "error")}


@app.get("/api/ocr/result/{job}")
def ocr_result(job: str) -> dict:
    rec = _jobs.get(job)
    if not rec or rec["kind"] != "ocr":
        raise HTTPException(404, "задача не найдена")
    if rec.get("state") != "done":
        raise HTTPException(409, "обработка ещё не завершена")
    rows = rec["rows"]
    tim = rec.get("seconds") or []
    return {
        "rows": rows,
        "review": [r["file"] for r in rows if r["needs_review"]],
        "summary": {
            "total": len(rows),
            "review": sum(r["needs_review"] for r in rows),
            "ok": sum(r["status"] == "ok" for r in rows),
            "errors": sum(r["status"] == "error" for r in rows),
            "mean_seconds": round(sum(tim) / max(len(tim), 1), 2),
        },
        "download": f"/api/ocr/download/{job}",
    }


@app.get("/api/ocr/download/{job}")
def ocr_download(job: str) -> FileResponse:
    rec = _jobs.get(job)
    if not rec or rec["kind"] != "ocr" or rec.get("state") != "done":
        raise HTTPException(404, "результат не найден")
    return FileResponse(rec["path"], filename="ocr_result.json", media_type="application/json")


@app.exception_handler(Exception)
def unhandled(_request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})
