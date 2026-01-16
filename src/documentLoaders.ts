import { existsSync, mkdirSync, readFileSync, writeFileSync } from "fs";
import pdfParse from "pdf-parse";
import { OpenAI } from "openai";
import { Document } from "@langchain/core/documents";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { PDF_PATH, AUDIO_PATH, TRANSCRIPT_CACHE_PATH } from "./config.js";

interface TranscriptionData {
  text: string;
  segments: Array<{
    start: number;
    end: number;
    text: string;
  }>;
  model_name: string;
}

export async function loadPdfDocuments(
  pdfPath: string = PDF_PATH
): Promise<Document[]> {
  const pdfBuffer = readFileSync(pdfPath);
  const pdfData = await pdfParse(pdfBuffer);

  const pages = pdfData.text.split(/\f/).filter((page: string) => page.trim());
  const docs: Document[] = [];

  pages.forEach((pageContent: string, index: number) => {
    docs.push({
      pageContent: pageContent.trim(),
      metadata: {
        source_type: "pdf",
        page_number: index + 1,
        source_path: pdfPath,
        source_display: `Presentation, Page ${index + 1}`,
      },
    });
  });

  return docs;
}

export async function transcribeAudioToDocument(
  audioPath: string = AUDIO_PATH,
  cachePath: string = TRANSCRIPT_CACHE_PATH,
  forceRecompute: boolean = false
): Promise<Document[]> {
  let transcriptionData: TranscriptionData | null = null;

  if (!forceRecompute && cachePath && existsSync(cachePath)) {
    const cachedContent = readFileSync(cachePath, "utf-8");
    transcriptionData = JSON.parse(cachedContent);
  } else {
    const openaiApiKey = process.env.OPENAI_API_KEY;
    if (!openaiApiKey) {
      throw new Error(
        "OPENAI_API_KEY environment variable is not set for audio transcription."
      );
    }

    const openai = new OpenAI({ apiKey: openaiApiKey });
    const audioFile = readFileSync(audioPath);

    const transcription = await openai.audio.transcriptions.create({
      file: new File([audioFile], "audio.mp3", { type: "audio/mpeg" }) as any,
      model: "whisper-1",
    });

    transcriptionData = {
      text: transcription.text.trim(),
      segments: [],
      model_name: "whisper-1",
    };

    if (cachePath) {
      mkdirSync(cachePath.substring(0, cachePath.lastIndexOf("/")), {
        recursive: true,
      });
      writeFileSync(
        cachePath,
        JSON.stringify(transcriptionData, null, 2),
        "utf-8"
      );
    }
  }

  const transcriptText = transcriptionData?.text.trim() ?? "";
  const segments = transcriptionData?.segments || [];

  const metadata: Record<string, any> = {
    source: audioPath,
    source_type: "audio",
    source_display: "Audio Transcript",
    whisper_model: transcriptionData?.model_name,
  };

  if (segments.length > 0) {
    metadata.segment_count = segments.length;
    metadata.segment_preview = segments[0]?.text || null;
  }
  if (cachePath) {
    metadata.transcript_cache_path = cachePath;
  }

  return [new Document({ pageContent: transcriptText, metadata })];
}

export async function ingestSources(
  pdfPath: string = PDF_PATH,
  audioPath: string = AUDIO_PATH,
  forceAudioRecompute: boolean = false
): Promise<Document[]> {
  if (!existsSync(pdfPath)) {
    throw new Error(`PDF not found at ${pdfPath}`);
  }
  if (!existsSync(audioPath)) {
    throw new Error(`Audio file not found at ${audioPath}`);
  }

  const pdfDocs = await loadPdfDocuments(pdfPath);
  const audioDocs = await transcribeAudioToDocument(
    audioPath,
    TRANSCRIPT_CACHE_PATH,
    forceAudioRecompute
  );

  return [...pdfDocs, ...audioDocs];
}

export async function chunkDocuments(
  documents: Document[],
  chunkSize: number = 1000,
  chunkOverlap: number = 200
): Promise<Document[]> {
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize,
    chunkOverlap,
  });

  const chunkedDocs = await splitter.splitDocuments(documents);

  chunkedDocs.forEach((chunk, idx) => {
    chunk.metadata = chunk.metadata || {};
    chunk.metadata.chunk_index = idx;
    chunk.metadata.source_type = chunk.metadata.source_type || "unknown";
    chunk.metadata.access_level = "public";

    if (!chunk.metadata.source_display) {
      const sourceType = chunk.metadata.source_type || "unknown";
      if (sourceType === "audio") {
        chunk.metadata.source_display = "Audio Transcript";
      } else if (sourceType === "pdf") {
        const pageNumber = chunk.metadata.page_number;
        if (pageNumber) {
          chunk.metadata.source_display = `Presentation, Page ${pageNumber}`;
        } else {
          chunk.metadata.source_display = "Presentation";
        }
      } else {
        chunk.metadata.source_display = "Unknown Source";
      }
    }
  });

  return chunkedDocs;
}
