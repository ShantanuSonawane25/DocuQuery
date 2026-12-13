from contextlib import asynccontextmanager
from functools import lru_cache
import json
import logging
from pathlib import Path
import sqlite3
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from app.config import Settings, get_settings
from app.database import ConversationNotFoundError, DocumentDatabase
from app.embeddings import EmbeddingConfigurationError, EmbeddingService
from app.answering import AnswerGenerationError, ChatService, QuestionAnsweringService
from app.pdf_processing import EmptyPDFError, InvalidPDFError
from app.retrieval import RetrievalService
from app.services import DocumentService, DuplicateDocumentError
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)


class DocumentResponse(BaseModel):
    id: str
    filename: str
    page_count: int
    chunk_count: int
    created_at: str | None = None


class UploadResult(BaseModel):
    id: str | None = None
    filename: str
    page_count: int | None = None
    chunk_count: int | None = None
    created_at: str | None = None
    status: str
    error: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=20_000)
    conversation_id: str | None = Field(default=None, max_length=128)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    stream: bool = False

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("Question must not be blank.")
        return question.strip()

    @field_validator("conversation_id")
    @classmethod
    def conversation_id_must_not_be_blank(cls, conversation_id: str | None) -> str | None:
        if conversation_id is not None and not conversation_id.strip():
            raise ValueError("Conversation ID must not be blank.")
        return conversation_id.strip() if conversation_id else None


class SourceCitation(BaseModel):
    citation_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    chunk_index: int
    chunk_text: str
    char_start: int
    char_end: int
    similarity_score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[SourceCitation]
    conversation_id: str


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    created_at: str
    updated_at: str


class MessageResponse(BaseModel):
    message_id: str
    conversation_id: str
    role: str
    content: str
    created_at: str


class ConversationResponse(ConversationSummary):
    messages: list[MessageResponse]


def _source_citations(chunks) -> list[SourceCitation]:
    return [
        SourceCitation(
            citation_id=f"S{index}",
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            chunk_text=chunk.text,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            similarity_score=chunk.similarity_score,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _chat_event_stream(service, database, question: str, conversation_id: str | None, chunks, citations):
    yield _sse({"type": "sources", "citations": [item.model_dump(mode="json") for item in citations]})
    answer_parts: list[str] = []
    try:
        for delta in service.answering.stream_answer(question, chunks):
            answer_parts.append(delta)
            yield _sse({"type": "token", "content": delta})
        answer = service.answering.clean_answer("".join(answer_parts), len(chunks))
        conversation = database.save_exchange(conversation_id, question, answer)
        yield _sse({
            "type": "complete",
            "answer": answer,
            "conversation_id": conversation["conversation_id"],
        })
    except AnswerGenerationError as error:
        logger.error("Streamed answer generation failed (error_type=%s).", type(error).__name__)
        yield _sse({"type": "error", "detail": str(error)})
    except (ConversationNotFoundError, sqlite3.Error) as error:
        logger.error("Streamed conversation persistence failed (error_type=%s).", type(error).__name__)
        detail = "Conversation not found." if isinstance(error, ConversationNotFoundError) else "Conversation storage is unavailable."
        yield _sse({"type": "error", "detail": detail})
    except Exception as error:
        logger.error("Streamed chat request failed (error_type=%s).", type(error).__name__)
        yield _sse({"type": "error", "detail": "Could not complete the answer."})


@lru_cache
def get_database(path: Path) -> DocumentDatabase:
    return DocumentDatabase(path)


def get_configured_database(
    settings: Annotated[Settings, Depends(get_settings)],
) -> DocumentDatabase:
    return get_database(settings.sqlite_path)


@lru_cache
def get_vector_store(path: Path, embedding_model: str) -> VectorStore:
    return VectorStore(path, embedding_model)


def get_embedding_service(settings: Annotated[Settings, Depends(get_settings)]) -> EmbeddingService:
    return EmbeddingService(
        settings.ollama_base_url,
        settings.ollama_embedding_model,
        settings.embedding_batch_size,
        settings.embedding_retries,
        settings.ollama_timeout_seconds,
        settings.ollama_keep_alive,
    )


def get_document_service(
    settings: Annotated[Settings, Depends(get_settings)],
    embeddings: Annotated[EmbeddingService, Depends(get_embedding_service)],
) -> DocumentService:
    return DocumentService(
        get_database(settings.sqlite_path),
        get_vector_store(settings.chroma_persist_directory, settings.ollama_embedding_model),
        embeddings,
        settings.chunk_size,
        settings.chunk_overlap,
    )


def get_chat_service(
    settings: Annotated[Settings, Depends(get_settings)],
    embeddings: Annotated[EmbeddingService, Depends(get_embedding_service)],
) -> ChatService:
    retrieval = RetrievalService(
        embeddings,
        get_vector_store(settings.chroma_persist_directory, settings.ollama_embedding_model),
        settings.retrieval_count,
        settings.relevance_threshold,
    )
    answering = QuestionAnsweringService(embeddings.client, settings.ollama_llm_model)
    return ChatService(retrieval, answering)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="RAG Document QA API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/documents",
    response_model=list[UploadResult],
    status_code=status.HTTP_201_CREATED,
    responses={207: {"description": "Some files were indexed and some failed."}},
)
async def upload_documents(
    files: Annotated[list[UploadFile], File(...)],
    settings: Annotated[Settings, Depends(get_settings)],
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> list[UploadResult]:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF file.")
    results: list[UploadResult] = []
    for upload in files:
        filename = Path(upload.filename or "").name
        try:
            if not filename.lower().endswith(".pdf"):
                results.append(UploadResult(filename=filename or "(unnamed)", status="failed", error="File name must end with .pdf."))
                continue
            content = await upload.read(settings.max_upload_bytes + 1)
            if len(content) > settings.max_upload_bytes:
                results.append(UploadResult(filename=filename, status="failed", error="File exceeds the upload size limit."))
                continue
            if not content.startswith(b"%PDF-"):
                results.append(UploadResult(filename=filename, status="failed", error="File does not have a PDF signature."))
                continue
            document = await run_in_threadpool(service.index_pdf, filename, content)
            results.append(UploadResult.model_validate({**document, "status": "indexed"}))
        except DuplicateDocumentError as error:
            results.append(UploadResult.model_validate({**error.document, "status": "duplicate"}))
        except InvalidPDFError as error:
            results.append(UploadResult(filename=filename, status="failed", error=str(error)))
        except EmptyPDFError as error:
            results.append(UploadResult(filename=filename, status="failed", error=str(error)))
        except EmbeddingConfigurationError as error:
            results.append(UploadResult(filename=filename, status="failed", error=str(error)))
        except Exception as error:
            logger.error("Document indexing failed (error_type=%s).", type(error).__name__)
            results.append(UploadResult(filename=filename, status="failed", error="Document indexing failed."))
        finally:
            await upload.close()
    if any(item.status == "failed" for item in results):
        response_status = status.HTTP_207_MULTI_STATUS if any(
            item.status in {"indexed", "duplicate"} for item in results
        ) else status.HTTP_422_UNPROCESSABLE_CONTENT
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=response_status,
            content=[item.model_dump(mode="json") for item in results],
        )
    return results


@app.get("/documents", response_model=list[DocumentResponse])
def list_documents(
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[dict]:
    return get_database(settings.sqlite_path).list_documents()


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: str,
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> None:
    if not service.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")


@app.post("/chat/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
    database: Annotated[DocumentDatabase, Depends(get_configured_database)],
) -> AskResponse:
    if request.conversation_id:
        try:
            existing = await run_in_threadpool(database.get_conversation, request.conversation_id)
        except sqlite3.Error as error:
            logger.error("Conversation lookup failed (error_type=%s).", type(error).__name__)
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable.") from error
        if existing is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    if request.stream:
        try:
            chunks = await run_in_threadpool(service.retrieve, request.question, request.document_ids)
        except EmbeddingConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except Exception as error:
            logger.error("Question retrieval failed (error_type=%s).", type(error).__name__)
            raise HTTPException(status_code=502, detail="Could not search the indexed documents.") from error

        citations = _source_citations(chunks)

        return StreamingResponse(
            _chat_event_stream(service, database, request.question, request.conversation_id, chunks, citations),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    try:
        result = await run_in_threadpool(service.ask, request.question, request.document_ids)
    except EmbeddingConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except AnswerGenerationError as error:
        logger.error("Question answering failed (error_type=%s).", type(error.__cause__).__name__ if error.__cause__ else type(error).__name__)
        raise HTTPException(status_code=502, detail=str(error)) from error
    except Exception as error:
        logger.error("Question retrieval failed (error_type=%s).", type(error).__name__)
        raise HTTPException(status_code=502, detail="Could not search the indexed documents.") from error

    try:
        conversation = await run_in_threadpool(
            database.save_exchange,
            request.conversation_id,
            request.question,
            result["answer"],
        )
    except ConversationNotFoundError as error:
        raise HTTPException(status_code=404, detail="Conversation not found.") from error
    except sqlite3.Error as error:
        logger.error("Conversation persistence failed (error_type=%s).", type(error).__name__)
        raise HTTPException(status_code=503, detail="Conversation storage is unavailable.") from error

    return AskResponse(
        answer=result["answer"],
        citations=_source_citations(result["sources"]),
        conversation_id=conversation["conversation_id"],
    )


@app.get("/chat/conversations", response_model=list[ConversationSummary])
def list_conversations(
    database: Annotated[DocumentDatabase, Depends(get_configured_database)],
) -> list[dict]:
    return database.list_conversations()


@app.get("/chat/conversations/{conversation_id}", response_model=ConversationResponse)
def get_conversation(
    conversation_id: str,
    database: Annotated[DocumentDatabase, Depends(get_configured_database)],
) -> dict:
    conversation = database.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@app.delete("/chat/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: str,
    database: Annotated[DocumentDatabase, Depends(get_configured_database)],
) -> None:
    if not database.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
