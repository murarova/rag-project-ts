import { Document } from "@langchain/core/documents";
import { BaseRetriever } from "@langchain/core/retrievers";
import { FaissStore } from "@langchain/community/vectorstores/faiss";
import { BM25Retriever } from "@langchain/community/retrievers/bm25";

function expandQuery(query: string): string {
  const queryLower = query.toLowerCase();
  const expansions: string[] = [];

  expansions.push(query);

  if (
    queryLower.includes("production") &&
    (queryLower.includes("do") || queryLower.includes("best"))
  ) {
    if (!queryLower.includes("best practices")) {
      expansions.push(
        query
          .replace(/Do's/gi, "best practices")
          .replace(/do's/gi, "best practices")
      );
    }
    if (queryLower.includes("do's") || queryLower.includes("dos")) {
      expansions.push(
        query
          .replace(/Do's/gi, "recommendations")
          .replace(/do's/gi, "recommendations")
      );
    }
  }

  if (queryLower.includes("rag") && !queryLower.includes("retrieval")) {
    expansions.push(
      query
        .replace(/RAG/gi, "retrieval augmented generation")
        .replace(/rag/gi, "retrieval augmented generation")
    );
  }

  return expansions.join(" ");
}

function applyMetadataFilter(
  doc: Document,
  filterDict: Record<string, any>
): boolean {
  if (!filterDict || Object.keys(filterDict).length === 0) {
    return true;
  }

  const docMetadata = doc.metadata;
  for (const [key, value] of Object.entries(filterDict)) {
    if (!(key in docMetadata)) {
      return false;
    }
    if (docMetadata[key] !== value) {
      return false;
    }
  }
  return true;
}

function docKey(doc: Document): string {
  const contentPreview = doc.pageContent.substring(0, 100);
  const metadataStr = JSON.stringify(
    Object.keys(doc.metadata)
      .sort()
      .map((k) => [k, doc.metadata[k]])
  );
  return `${contentPreview}|${metadataStr}`;
}

export class HybridRetriever extends BaseRetriever {
  static lc_name(): string {
    return "HybridRetriever";
  }

  get lc_namespace(): string[] {
    return ["rag-project-ts", "retrievers"];
  }

  private vectorStore: FaissStore;
  private k: number;
  private vectorWeight: number;
  private bm25Weight: number;
  private metadataFilter: Record<string, any>;
  private bm25Retriever: BM25Retriever;
  private docKeyToDoc: Map<string, Document>;
  private docKeyFunc: (doc: Document) => string;

  constructor(
    vectorStore: FaissStore,
    documents: Document[],
    k: number = 4,
    vectorWeight: number = 0.5,
    bm25Weight: number = 0.5,
    metadataFilter: Record<string, any> = {}
  ) {
    super();
    this.vectorStore = vectorStore;
    this.k = k;
    this.vectorWeight = vectorWeight;
    this.bm25Weight = bm25Weight;
    this.metadataFilter = metadataFilter;

    this.bm25Retriever = BM25Retriever.fromDocuments(documents, {
      k: this.k * 2,
    });

    this.docKeyFunc = docKey;
    this.docKeyToDoc = new Map();
    documents.forEach((doc) => {
      this.docKeyToDoc.set(this.docKeyFunc(doc), doc);
    });
  }

  async _getRelevantDocuments(query: string): Promise<Document[]> {
    const expandedQuery = expandQuery(query);

    const searchKwargs: any = { k: this.k * 2 };
    if (Object.keys(this.metadataFilter).length > 0) {
      searchKwargs.filter = this.metadataFilter;
    }

    const vectorDocs = await this.vectorStore.similaritySearch(
      expandedQuery,
      this.k * 2,
      this.metadataFilter
    );

    let filteredVectorDocs = vectorDocs;
    if (Object.keys(this.metadataFilter).length > 0) {
      filteredVectorDocs = vectorDocs.filter((doc) =>
        applyMetadataFilter(doc, this.metadataFilter)
      );
    }

    let bm25Docs = await this.bm25Retriever.invoke(expandedQuery);
    if (Object.keys(this.metadataFilter).length > 0) {
      bm25Docs = bm25Docs.filter((doc) =>
        applyMetadataFilter(doc, this.metadataFilter)
      );
    }

    const vectorDocMap = new Map<string, Document>();
    for (const vecDoc of filteredVectorDocs) {
      const vecKey = this.docKeyFunc(vecDoc);
      vectorDocMap.set(vecKey, this.docKeyToDoc.get(vecKey) || vecDoc);
    }

    const docScores = new Map<string, { doc: Document; score: number }>();

    filteredVectorDocs.forEach((vecDoc, rank) => {
      const key = this.docKeyFunc(vecDoc);
      const doc = vectorDocMap.get(key) || vecDoc;
      if (!docScores.has(key)) {
        docScores.set(key, { doc, score: 0.0 });
      }
      const entry = docScores.get(key)!;
      entry.score += this.vectorWeight / (60 + rank + 1);
    });

    bm25Docs.forEach((doc, rank) => {
      const key = this.docKeyFunc(doc);
      if (!docScores.has(key)) {
        docScores.set(key, { doc, score: 0.0 });
      }
      const entry = docScores.get(key)!;
      entry.score += this.bm25Weight / (60 + rank + 1);
    });

    const sortedDocs = Array.from(docScores.values())
      .sort((a, b) => b.score - a.score)
      .slice(0, this.k)
      .map((item) => item.doc);

    return sortedDocs;
  }
}

export async function buildRetriever(
  vectorStore: FaissStore,
  documents: Document[] | null = null,
  k: number = 4,
  useHybrid: boolean = true,
  metadataFilter: Record<string, any> | null = null
): Promise<BaseRetriever> {
  if (useHybrid) {
    if (!documents) {
      throw new Error("documents parameter is required for hybrid search");
    }
    return new HybridRetriever(
      vectorStore,
      documents,
      k,
      0.45,
      0.55,
      metadataFilter || {}
    );
  } else {
    const searchKwargs: any = { k };
    if (metadataFilter) {
      searchKwargs.filter = metadataFilter;
    }
    return vectorStore.asRetriever(searchKwargs);
  }
}
