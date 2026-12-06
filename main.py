from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import certifi
import pymysql
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("mdiar-editor")

app = FastAPI(title="Mdiar Editor v2.0", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

MAX_ROWS = 500
MAX_SQL_LENGTH = 50_000

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-4-hydrogen"
).strip()

PROJECTS_DB_PATH = Path(
    os.getenv(
        "PROJECTS_DB_PATH",
        str(BASE_DIR / "projects.db")
    )
)

FORBIDDEN_SQL = re.compile(
    r"\b(DROP\s+DATABASE|CREATE\s+DATABASE|ALTER\s+DATABASE|USE\s+|GRANT\s+|REVOKE\s+|SHUTDOWN)\b",
    re.IGNORECASE,
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)


def get_storage() -> sqlite3.Connection:
    PROJECTS_DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(PROJECTS_DB_PATH),
        timeout=30.0
    )

    connection.row_factory = sqlite3.Row
    return connection


def init_storage() -> None:
    with get_storage() as db:
        db.execute("PRAGMA journal_mode=WAL;")

        db.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                slug TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                query TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        columns = {
            row["name"]
            for row in db.execute(
                "PRAGMA table_info(projects)"
            ).fetchall()
        }

        if "updated_at" not in columns:
            db.execute(
                "ALTER TABLE projects ADD COLUMN updated_at TEXT"
            )


init_storage()


class SQLRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=MAX_SQL_LENGTH
    )


class AIRequest(BaseModel):
    prompt: str = Field(default="", max_length=8000)
    current_sql: str = Field(default="", max_length=MAX_SQL_LENGTH)
    error_msg: str = Field(default="", max_length=8000)


class ProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    slug: str = Field(default="", max_length=80)
    query: str = Field(default="", max_length=MAX_SQL_LENGTH)


def make_slug(value: str) -> str:
    replacements = {
        "o'": "o",
        "g'": "g",
        "o‘": "o",
        "g‘": "g",
        "o’": "o",
        "g’": "g",
        "oʻ": "o",
        "gʻ": "g",
    }

    slug = value.lower().strip()

    for old, new in replacements.items():
        slug = slug.replace(old, new)

    return re.sub(
        r"[^a-z0-9]+",
        "-",
        slug
    ).strip("-")


def get_db_connection():
    required = (
        "TIDB_HOST",
        "TIDB_USER",
        "TIDB_PASSWORD",
        "TIDB_DATABASE"
    )

    missing = [
        key
        for key in required
        if not os.getenv(key)
    ]

    if missing:
        raise RuntimeError(
            "Server sozlamalari to'liq emas: "
            + ", ".join(missing)
        )

    return pymysql.connect(
        host=os.environ["TIDB_HOST"],
        port=int(os.getenv("TIDB_PORT", "4000")),
        user=os.environ["TIDB_USER"],
        password=os.environ["TIDB_PASSWORD"],
        database=os.environ["TIDB_DATABASE"],
        ssl={"ca": certifi.where()},
        connect_timeout=15,
        read_timeout=30,
        write_timeout=30,
        cursorclass=pymysql.cursors.DictCursor,
        charset="utf8mb4",
        autocommit=False,
        client_flag=pymysql.constants.CLIENT.MULTI_STATEMENTS,
    )


def clean_sql(text: str) -> str:
    result = (text or "").strip()

    result = re.sub(
        r"^```(?:sql|mysql)?\s*",
        "",
        result,
        flags=re.IGNORECASE
    )

    result = re.sub(
        r"\s*```$",
        "",
        result
    )

    return result.strip()


def ai_error_message(exc: Exception) -> str:
    message = str(exc).lower()

    if "429" in message or "resource_exhausted" in message or "quota" in message:
        return (
            "Gemini API so'rov limiti tugadi. "
            "AI Studio limitlarini tekshiring."
        )

    if "401" in message or "api key" in message or "unauthenticated" in message:
        return (
            "Gemini API kaliti noto'g'ri yoki topilmadi. "
            "Render Environment bo'limida GEMINI_API_KEY ni tekshiring."
        )

    if "403" in message or "permission" in message:
        return (
            "Gemini API uchun ruxsat yo'q. "
            "API kalit ruxsatlarini tekshiring."
        )

    if "404" in message or "not found" in message:
        return f"Gemini modeli topilmadi: {GEMINI_MODEL}"

    if "503" in message or "unavailable" in message or "504" in message:
        return "Gemini xizmati vaqtincha band."

    return (
        "Gemini API bilan bog'lanishda xatolik yuz berdi. "
        "Render loglarini tekshiring."
    )


# API HOLATI

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": "Mdiar Editor",
        "version": app.version,
        "ai_ready": gemini_client is not None,
        "ai_model": GEMINI_MODEL,
    }


# GEMINI AI SQL

@app.post("/ai-sql")
def generate_ai_sql(req: AIRequest):

    if gemini_client is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "message": (
                    "Serverda GEMINI_API_KEY sozlanmagan. "
                    "Render Environment bo'limiga API kalitni qo'shing."
                ),
            },
        )

    if not req.prompt.strip() and not req.error_msg.strip():
        raise HTTPException(
            status_code=400,
            detail="AI uchun topshiriq yozing."
        )

    system_instruction = (
        "Sen Mdiar Editor v2.0 ichidagi tajribali "
        "MySQL va TiDB SQL dasturchisisan. "
        "Foydalanuvchi so'roviga mos, sintaksisi to'g'ri SQL yoz. "
        "Javobda FAQAT SQL kod bo'lsin. "
        "Markdown va izoh matnlarini yozma. "
        "CREATE DATABASE, DROP DATABASE, ALTER DATABASE, "
        "USE, GRANT, REVOKE va SHUTDOWN buyruqlarini yozma. "
        "Mavjud SQL kontekstini hisobga ol. "
        "Xatoni tuzatishda to'liq ishlaydigan SQL qaytar. "
        "Foydalanuvchi aniq so'ramasa DROP, TRUNCATE yoki "
        "shartsiz DELETE ishlatma."
    )

    if req.error_msg.strip():
        task = (
            "Quyidagi SQL koddagi xatoni tuzat. "
            "To'liq, ishga tayyor SQL qaytar.\n\n"
            f"Hozirgi SQL:\n{req.current_sql}\n\n"
            f"Xatolik xabari:\n{req.error_msg}"
        )
    else:
        # F-string ichidagi qo'shtirnoq xatosi tuzatildi.
        existing_sql = req.current_sql or "(bo'sh)"

        task = (
            f"Foydalanuvchi topshirig'i:\n"
            f"{req.prompt.strip()}\n\n"
            f"Muharrirdagi mavjud SQL (kontekst):\n"
            f"{existing_sql}"
        )

    try:
        interaction = gemini_client.interactions.create(
            model=GEMINI_MODEL,
            system_instruction=system_instruction,
            input=task,
            store=False,
        )

        sql = clean_sql(
            getattr(interaction, "output_text", "") or ""
        )

        if not sql:
            raise RuntimeError(
                "Gemini javobida SQL matni topilmadi"
            )

        if FORBIDDEN_SQL.search(sql):
            return {
                "status": "error",
                "message": (
                    "AI xavfsizlik qoidalariga mos bo'lmagan "
                    "SQL qaytardi."
                ),
            }

        return {
            "status": "success",
            "sql": sql,
            "model": GEMINI_MODEL,
        }

    except Exception as exc:
        logger.exception("Gemini SQL generation failed")

        return JSONResponse(
            status_code=502,
            content={
                "status": "error",
                "message": ai_error_message(exc),
            },
        )


# ASOSIY HTML

@app.get("/", response_class=HTMLResponse)
def home():
    index_file = BASE_DIR / "index.html"

    if index_file.exists():
        return index_file.read_text(encoding="utf-8")

    return JSONResponse({
        "status": "ok",
        "message": "Mdiar Editor API ishlayapti."
    })


# LOYIHANI SAQLASH

@app.post("/save")
def save_project(req: ProjectRequest):
    name = req.name.strip()

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Loyiha nomini kiriting."
        )

    slug = make_slug(req.slug.strip() or name)

    if not slug:
        raise HTTPException(
            status_code=400,
            detail="Link nomi noto'g'ri."
        )

    with get_storage() as db:
        db.execute(
            """
            INSERT INTO projects
                (slug, name, query, updated_at)
            VALUES
                (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(slug) DO UPDATE SET
                name = excluded.name,
                query = excluded.query,
                updated_at = CURRENT_TIMESTAMP
            """,
            (slug, name, req.query),
        )

    return {
        "status": "success",
        "name": name,
        "slug": slug,
        "url": f"/p/{slug}"
    }


# SAQLANGAN LOYIHANI OCHISH

@app.get("/p/{slug}", response_class=HTMLResponse)
def open_project(slug: str):
    with get_storage() as db:
        project = db.execute(
            "SELECT slug FROM projects WHERE slug = ?",
            (slug,)
        ).fetchone()

    if project is None:
        raise HTTPException(
            status_code=404,
            detail="Loyiha topilmadi."
        )

    index_file = BASE_DIR / "index.html"

    if index_file.exists():
        return index_file.read_text(encoding="utf-8")

    return JSONResponse({"status": "ok", "slug": slug})


# LOYIHA MA'LUMOTLARI

@app.get("/api/projects/{slug}")
def get_project(slug: str):
    with get_storage() as db:
        project = db.execute(
            """
            SELECT slug, name, query, updated_at
            FROM projects
            WHERE slug = ?
            """,
            (slug,)
        ).fetchone()

    if project is None:
        raise HTTPException(
            status_code=404,
            detail="Loyiha topilmadi."
        )

    return dict(project)


# SQL RUNNER - TIDB

@app.post("/run")
def run_sql(req: SQLRequest):
    query = req.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="SQL so'rov bo'sh bo'lmasligi kerak."
        )

    blocked = FORBIDDEN_SQL.search(query)

    if blocked:
        return {
            "status": "error",
            "message": (
                f"Xavfsizlik sababli "
                f"'{blocked.group(0).strip()}' "
                f"buyrug'iga ruxsat berilmagan."
            ),
        }

    connection = None
    started = time.perf_counter()

    try:
        connection = get_db_connection()

        tables: list[dict[str, Any]] = []
        affected_rows = 0

        with connection.cursor() as cursor:
            cursor.execute(query)

            while True:
                if cursor.description:
                    columns = [
                        column[0]
                        for column in cursor.description
                    ]

                    raw_rows = cursor.fetchmany(MAX_ROWS)

                    rows = [
                        {
                            key: (
                                value.decode("utf-8", errors="replace")
                                if isinstance(value, (bytes, bytearray))
                                else value
                            )
                            for key, value in row.items()
                        }
                        for row in raw_rows
                    ]

                    tables.append({
                        "columns": columns,
                        "rows": rows
                    })

                elif cursor.rowcount and cursor.rowcount > 0:
                    affected_rows += cursor.rowcount

                if not cursor.nextset():
                    break

        connection.commit()

        elapsed_ms = round(
            (time.perf_counter() - started) * 1000,
            2
        )

        return {
            "status": "success",
            "tables": tables,
            "affected_rows": affected_rows,
            "time_ms": elapsed_ms,
            "max_rows": MAX_ROWS,
        }

    except Exception as exc:
        if connection:
            connection.rollback()

        logger.exception("SQL execution failed")

        return {
            "status": "error",
            "message": str(exc)
        }

    finally:
        if connection:
            connection.close()