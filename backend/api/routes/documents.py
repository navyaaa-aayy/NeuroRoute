
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.api.routes.infer import (
    qdrant_store,
    qdrant_client,
    embedding_provider,
)
from backend.api.routes.tools import verify_tool_api_key
from backend.retrieval.document import RetrievedDocument
from backend.retrieval.indexer import QdrantDocumentIndexer
from backend.schemas.document import IndexDocumentsRequest


logger = logging.getLogger("neuroroute.api.documents")

router = APIRouter(
    dependencies=[Depends(verify_tool_api_key)],
)

document_indexer = QdrantDocumentIndexer(
    client=qdrant_client,
    collection_name="neuroroute_documents",
    embedding_provider=embedding_provider,
)


@router.post(
    "/documents/index",
    tags=["Documents"],
    summary="Index documents for retrieval",
)
async def index_documents(
    request: IndexDocumentsRequest,
    http_request: Request,
):
    request_id = getattr(
        http_request.state,
        "request_id",
        None,
    ) or str(uuid4())

    try:
        await qdrant_store.initialize()

        documents = [
            RetrievedDocument(
                content=document.content,
                source=document.source,
                score=1.0,
                metadata=document.metadata,
            )
            for document in request.documents
        ]

        indexed_count = await document_indexer.index_documents(
            documents
        )

        logger.info(
            "documents_indexed",
            extra={
                "request_id": request_id,
                "document_count": indexed_count,
            },
        )

        return {
            "request_id": request_id,
            "status": "success",
            "indexed_documents": indexed_count,
            "message": "Documents indexed successfully.",
        }

    except Exception as exc:
        logger.exception(
            "document_indexing_failed",
            extra={
                "request_id": request_id,
                "error_type": type(exc).__name__,
            },
        )

        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "request_id": request_id,
                "error": {
                    "code": "DOCUMENT_INDEXING_FAILED",
                    "message": (
                        "Documents could not be indexed. "
                        "Check the embedding and retrieval services."
                    ),
                },
            },
        ) from exc


@router.get(
    "/documents",
    tags=["Documents"],
    summary="List indexed documents",
)
async def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: str | None = Query(default=None),
):
    try:
        await qdrant_store.initialize()

        result = await qdrant_store.list_documents(
            limit=limit,
            offset=offset,
        )

        total_documents = await qdrant_store.count_documents()

        return {
            "status": "success",
            "total_documents": total_documents,
            "returned_documents": len(result["documents"]),
            "limit": limit,
            "next_page_offset": result["next_page_offset"],
            "documents": result["documents"],
        }

    except Exception as exc:
        logger.exception(
            "document_listing_failed",
            extra={"error_type": type(exc).__name__},
        )

        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "message": "Unable to retrieve indexed documents.",
            },
        ) from exc


@router.get(
    "/documents/stats",
    tags=["Documents"],
    summary="Get document collection statistics",
)
async def get_document_stats():
    try:
        await qdrant_store.initialize()

        total_documents = await qdrant_store.count_documents()

        return {
            "status": "success",
            "collection_name": qdrant_store.collection_name,
            "total_documents": total_documents,
            "collection_available": True,
        }

    except Exception as exc:
        logger.exception(
            "document_stats_failed",
            extra={"error_type": type(exc).__name__},
        )

        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "message": "Unable to retrieve document statistics.",
            },
        ) from exc


@router.delete(
    "/documents/{document_id}",
    tags=["Documents"],
    summary="Delete an indexed document",
)
async def delete_document(document_id: str):
    try:
        await qdrant_store.initialize()

        deleted = await qdrant_store.delete_document(document_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail={
                    "status": "error",
                    "message": "Document not found.",
                },
            )

        logger.info(
            "document_deleted",
            extra={"document_id": document_id},
        )

        return {
            "status": "success",
            "deleted_document_id": document_id,
            "message": "Document deleted successfully.",
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "document_deletion_failed",
            extra={
                "document_id": document_id,
                "error_type": type(exc).__name__,
            },
        )

        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "message": "Unable to delete the document.",
            },
        ) from exc
