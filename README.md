# RAG Pipeline Project (TypeScript)

A production-ready Retrieval-Augmented Generation (RAG) pipeline that enables question-answering over PDF presentations and audio transcripts using Google Gemini AI, ChromaDB vector store, and hybrid search (vector similarity + BM25).

## Features

- **Multi-source Document Processing**: Loads and processes both PDF presentations and audio transcripts
- **Hybrid Search**: Combines vector similarity search (FAISS) with BM25 keyword search for improved retrieval accuracy
- **Incremental Re-indexing**: Automatically detects document changes and only re-indexes modified content
- **Metadata Filtering**: Security-critical access control with metadata-based filtering (default: public documents only)
- **Query Expansion**: Automatically expands queries with synonyms and related terms for better matching
- **Simplified Source Citations**: Clean source attribution (e.g., "Source: Audio Transcript" or "Source: Presentation, Page 19")
- **Interactive CLI**: Command-line interface with interactive mode for multiple questions

## Project Structure

```
rag-project-ts/
├── src/                       # Source code
│   ├── config.ts             # Configuration and paths
│   ├── documentLoaders.ts    # PDF and audio document loading
│   ├── models.ts             # LLM and embedding model initialization
│   ├── indexing.ts           # Vector store building and incremental indexing
│   ├── retrieval.ts          # Hybrid retrieval with BM25 and vector search
│   ├── ragChain.ts           # RAG chain construction
│   ├── cli.ts                # Command-line interface
│   └── ragPipeline.ts        # Main entry point
├── assets/                    # Source documents
│   ├── presentation.pdf      # PDF presentation
│   ├── audio.mp3            # Audio file
│   └── audio_transcript.json # Cached audio transcription
├── dist/                      # Compiled JavaScript (generated)
├── vectorstore/              # FAISS vector store (generated)
├── .index_manifest.json      # Index manifest for change detection (generated)
├── package.json              # Dependencies
├── tsconfig.json             # TypeScript configuration
├── .gitignore                # Git ignore rules
└── README.md                 # This file
```

## Installation

### Prerequisites

- Node.js 18 or higher
- npm or yarn
- Google API key with access to Gemini models
- OpenAI API key (for audio transcription using Whisper)

### Setup

1. **Navigate to the project directory:**

   ```bash
   cd rag-project-ts
   ```

2. **Install dependencies:**

   ```bash
   npm install
   ```

3. **Set up environment variables:**

   Create a `.env` file in the project root:

   ```bash
   GOOGLE_API_KEY=your_google_api_key_here
   OPENAI_API_KEY=your_openai_api_key_here
   ```

   Or export them in your shell:

   ```bash
   export GOOGLE_API_KEY=your_google_api_key_here
   export OPENAI_API_KEY=your_openai_api_key_here
   ```

4. **Copy assets from the Python project:**

   Copy the `assets` directory from the Python project to this TypeScript project:

   ```bash
   cp -r ../rag-project/assets ./assets
   ```

## Usage

### Build the project

```bash
npm run build
```

### Interactive Mode

Run the application in interactive mode to ask questions:

```bash
npm start
```

Or use tsx for development:

```bash
npm run dev
```

The application will start in interactive mode, allowing you to ask multiple questions. Type `exit`, `quit`, or `q` to stop.

### Force Rebuild Index

Rebuild the entire vector store from scratch:

```bash
npm start -- --force-rebuild
```

## Differences from Python Version

- Uses OpenAI Whisper API for audio transcription instead of local Whisper installation
- Uses `pdf-parse` for PDF processing instead of PyPDFLoader
- Uses `BM25Retriever` from `@langchain/community` for BM25 search instead of `rank-bm25`
- Uses FAISS for vector storage (local file-based) instead of ChromaDB
- TypeScript type safety throughout the codebase
- ES modules instead of Python modules
- Only requires `GOOGLE_API_KEY` (no OpenAI API key needed)

## License

This project is provided as-is for educational and development purposes.
