from langchain_community.retrievers import WikipediaRetriever
from ingestion.vector_db import BuildKnowledge, sanitize_collection_name
from ingestion.ingest import collection_name_for, ensure_ingested, load_chunks
from langchain_core.runnables import Runnable
from langchain_core.documents import Document
from typing import Literal,Optional
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
class Retrival(Runnable):
    """Query an index. Building one is `ingestion.ingest`'s job, not this class's.

    Pass `docs` to build-then-query, as every caller used to. Omit it to OPEN a
    collection an earlier run already wrote — no loading, no chunking, no embedding of
    the corpus, which is what lets a conversation start against an existing index at
    roughly the cost of the query itself (R1 in docs/architecture_review.md).

    Omitting `docs` when no such collection exists raises `CollectionNotFoundError`
    rather than quietly querying an empty store.
    """
    def __init__(self,docs:Optional[list[Document]] = None,mode:Literal["mmr","simple","mqr","wiki"] = "simple",collection_name:Optional[str] = "Default",path : Optional[str] = None):
        #mqr stands for multi query retrival
        self.docs = docs
        self.mode = mode
        self.path = path
        #sanitized through the shared helper so the name this queries is byte-identical
        #to the one ingestion wrote; two copies of the regex is two ways to disagree
        self.collection_name = sanitize_collection_name(collection_name)
        self.llm = Ollama(model="mistral",temperature = 0)#this llm is only for removing ambiguity not for reasoning
        class schema(BaseModel):
            multi_query : list[str] = Field(description="Write 5 more queries similar to the user's query to remove the ambiguity of the original query.")
        self.parser = PydanticOutputParser(pydantic_object=schema)
        if self.mode == "wiki" and not self.docs:
            #the wiki branch goes to Wikipedia and never touches the vector store, so
            #demanding a collection it will not read would fail a perfectly valid caller.
            #Docs still build one when given, so nothing that ingested this way regresses.
            self.vector_store = None
        else:
            builder = BuildKnowledge(docs = self.docs,persist_directory_path=self.path)
            self.vector_store = builder.invoke({"collection_name" : self.collection_name})
    def invoke(self,input,config=None):
        k : int = input.get("k",4)
        lambda_mult : Optional[float] = input.get("lambda_mult",0.5)
        query : str = input.get("query",None)
        language : Optional[str] = input.get("language","en")
        template1 = PromptTemplate(
                template="""You MUST return ONLY valid JSON.
Do not explain anything.
Do not add text before or after JSON.
User query:
{query}
Return exactly this format:
{format_instructions}
""",input_variables=["query"],partial_variables={"format_instructions" : self.parser.get_format_instructions()}
            )
        if self.mode == "mmr":
            retreiver = self.vector_store.as_retriever(
                search_type = "mmr",
                search_kwargs = {"k":k,"lambda_mult":lambda_mult}
            )
            context = retreiver.invoke(query)
            #now join the context----------
            return {
                "query" : query,
                "context" : context,
                "mode" : self.mode
            }
        elif self.mode == "simple":
            retreiver = self.vector_store.as_retriever(
                search_kwargs = {"k":k}
            )
            context = retreiver.invoke(query)
            return {
                "query" : query,
                "context" : context,
                "mode" : self.mode
            }
            #now join the context-----------
        elif self.mode == "mqr":
            chain = template1 | self.llm | self.parser
            response = chain.invoke({"query": query})
            #this response is <class '__main__.Schema'>
            queries = response.multi_query
            context = []
            retreiver = self.vector_store.as_retriever(
                search_kwargs = {"k":k}
            )
            for query_s in queries:
                result = retreiver.invoke(query_s)
                context.extend(result)
            return {
                "query" : query,
                "context" : context,
                "mode" : self.mode
            }
        elif self.mode == "wiki":
            retreiver = WikipediaRetriever(top_k_results=k,lang=language)
            docs = retreiver.invoke(query)
            return {
                "query":query,
                "context" : docs,
                "mode": self.mode
            }

def open_retrieval(file_path,
                   mode_docs: Optional[str] = "pdf",
                   glob_pattern: Optional[str] = None,
                   mode_chunks: Optional[Literal["recursive", "semantic"]] = "recursive",
                   persist_directory_path: Optional[str] = None,
                   mode: Literal["mmr", "simple", "mqr", "wiki"] = "simple") -> "Retrival":
    """A `Retrival` over `file_path`: what every pipeline constructor needs.

    On disk: ingest only if the collection is missing, then open it by name (R1, free
    warm start). In memory (`persist_directory_path=None`, every constructor's default):
    there is nothing to open by name later, so the chunks go to the one `Retrival` that
    builds AND queries the store. Splitting those two steps here is what broke every
    pipeline built without a persist path in 5b2c04f.
    """
    if persist_directory_path:
        name = ensure_ingested(file_path=file_path, mode_docs=mode_docs,
                               glob_pattern=glob_pattern, mode_chunks=mode_chunks,
                               persist_directory_path=persist_directory_path)
        return Retrival(mode=mode, collection_name=name, path=persist_directory_path)
    chunks = load_chunks(file_path, mode_docs=mode_docs, glob_pattern=glob_pattern,
                         mode_chunks=mode_chunks)
    return Retrival(docs=chunks, mode=mode, collection_name=collection_name_for(file_path),
                    path=None)
