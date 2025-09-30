---
title: Resourcedb Testing
emoji: 👁
colorFrom: red
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# Report Management System

This is a Streamlit web application for managing reports (e.g., theses, DEPPP files). It supports uploading multiple PDFs, extracting metadata (title, publisher, abstract), analyzing abstracts with custom summarization, classifying topics, detecting entities, storing data in a Supabase database with pgvector for embeddings, and providing semantic search via RAG chat.

## Features
- **Upload Report**: Upload PDFs; extracts title (metadata or heuristic), publisher, abstract (heuristic detection), and prevents duplicates via content hash.
- **Abstract Analysis**: Custom sentence-ranking summarization using embeddings.
- **Storage**: Stores data, embeddings (via pgvector), and metadata in Supabase with deduplication.
- **View Database**: Tabular view with edit/delete functionality.
- **RAG Chat & Analysis**: Query reports (e.g., "Summarize AI reports") using semantic search (cosine similarity on embeddings), with highlighted snippets and PDF downloads or "Physical Book" classification.
- **Admin View**: Password-protected tab for classification details.

## Tech Stack
- Streamlit for UI
- PyPDF2 for PDF parsing
- Transformers and Sentence-Transformers for NLP (generation, classification, NER, embeddings)
- Regex for text extraction
- Supabase with pgvector for database and vector search
- NumPy/Pandas for data handling

## Setup for Hugging Face Spaces
1. Push repository to GitHub (public for free tier).
2. Create a new Space on Hugging Face, select "Docker" as the template.
3. Upload files:
   - `Dockerfile`
   - `requirements.txt`
   - `app.py`
   - `README.md`
4. Set up Secrets in Space dashboard > Settings > Repository secrets:
   SUPA_URL=https://ixusrqqapndjaavkgmdq.supabase.co
   SUPA_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Iml4dXNycXFhcG5kamFhdmtnbWRxIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTg2ODYzNTIsImV4cCI6MjA3NDI2MjM1Mn0.yIzjbaVUyA7YOjFuoX2XNZWlWKItX7fptvgWS4aYLjs
5. Set up Supabase database:
- Create a project at [supabase.com](https://supabase.com).
- In SQL Editor, enable extensions and create the `reports` table:
  ```sql
  CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
  CREATE EXTENSION IF NOT EXISTS "vector";
  CREATE TABLE reports (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title TEXT,
    publisher TEXT,
    abstract TEXT,
    analysis TEXT,
    classification JSONB,
    entities JSONB,
    embedding VECTOR(384),
    content_hash TEXT UNIQUE,
    file_path TEXT,
    full_text TEXT,
    created_at TIMESTAMP DEFAULT NOW()
  );
  CREATE INDEX reports_embedding_idx ON reports USING hnsw (embedding vector_cosine_ops);
6.Re-upload any existing reports after schema update.