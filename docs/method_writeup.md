```nix
code_url: https://github.com/Duppal147/Machine-Learning-Marathon-26/tree/main   # TODO: swap for a tag once you cut one
writeup_url: https://github.com/Duppal147/Machine-Learning-Marathon-26/blob/claude/happy-ritchie-wommql/docs/method_writeup.md   # TODO: point at main after merging
generation_model: qwen3.8-27b           # what writes the answers (temperature 0)
embedding_model: qwen3-vl-embedding-8b  # dense index in ChromaDB, fused with BM25 (lexical, no model)
reranker_model: BAAI/bge-reranker-large # cross-encoder over the top 40 RRF candidates
other_models: qwen3.8-27b as the vision model that reads charts (index time and answer-time re-reads) and writes follow-up searches after an abstention; no judge, no router
leaderboard_score: 0.956                # public leaderboard, v14 (v13 also 0.956); TODO: confirm this is the submission you selected
external_data: none                     # no fine-tuning; only the provided WattBot corpus and pretrained models
hardware: TODO                          # chat and embedding models served by the UW BadgerBrain gateway; reranker run locally
cost_estimate: TODO
wall_clock: TODO
```

# 3. Methods

Our pipeline comprises nine parts:

1. **Convert papers into usable formats.** Our dataset contains pdfs with text, images, and tables. We downloaded the exact arXiv versions named in the metadata, then used the Python package Docling to parse pdfs into JSON and convert images into standalone files. Images were read in and described by qwen3.8-27b, with the text becoming input alongside other text and figure captions.
2. **Dividing papers into manageable sizes (called chunking).** LLMs cannot efficiently process many papers at once, let alone individual papers or even sections of a paper. Papers need to be divided into small enough "chunks" without too much information that they later clog the context window of the LLM with unnecessary details. Additionally, chunks still need to be large enough that they contain enough semantically similar language to a question that they are retrieved later. We tried several strategies for chunking: a fixed length of 300 tokens (with 50 token overlap), embedding whole sections with only splits after reaching 1200 tokens, and a hybrid version that tried to keep sections together (although splits after no more than 400 tokens) and keeps tables as a single chunk. The hybrid version worked the best. The hybrid strategy also added the headings and subheadings of the section to each chunk to pull more relevant chunks. Each chart reading becomes its own extra chunk, so the text chunks are unchanged.
3. **Embed the chunks in a model.** We used qwen3-vl-embedding-8b to create our embeddings, creating a 4096-dimension array that describes the location of the chunk in the LLM's vector space. These are stored in chromaDB. We also tried bge-base-en-v1.5, but it performed worse.
4. **Embed the question in a model.** The question needs to be embedded in the same model in which the chunks were embedded, so we used qwen3-vl-embedding-8b.
5. **Search for the nearest 50 embeddings to the question's embedding.** We used chromaDB's implementation of cosine similarity to find the nearest chunks in semantic similarity. The returned chunks should contain words that are similar in meaning to the words in the question.
6. **Conduct a keyword search for the 50 most similar chunks.** Keyword searching can also unearth a complementary set of chunks with the exact phrasing as the question. We use BM25 (with custom settings of k1=1.5, b=0.75) to conduct a keyword search. We also tried the algorithm TF-IDF, although it performed worse.
7. **Sort the importance of returned chunks and combine results from the other retrievers.** Although both the embeddings and keyword search returns many relevant chunks, the chunk(s) that contains the answer may not be at the top. We used reciprocal rank fusion (RRF) to combine the top 50 chunks from both methods into a single list by combining a chunk's relative rank into both lists into a single score. We then used BAAI/bge-reranker-large to reorder the top chunks from RRF by using sentence-transformers to score the relevance of the chunk to question. In our tests the top 20 from RRF contained the correct answer in 97% of cases. We tried many combinations of different re-rankers and methods of combining lists, finding the settings we described above to perform best.
8. **Use an LLM to answer the question.** We generate an answer by feeding the question and the top 20 chunks after reranking 40 candidates as context to qwen3.8-27b (temperature 0). Several additions raised our public score from 0.823 to 0.912:
   - We add up to three tables that the retrieved passages mention.
   - We re-read the original image of up to two retrieved charts with the question, since values estimated at indexing time can be off.
   - The prompt tells the model to prefer a value stated in the text over a chart estimate.
   - Every answer must quote its evidence verbatim, and a reply that fails this check is re-asked with the error.
   - If the model abstains, it writes follow-up searches for the missing facts and tries again. If it still abstains, it re-reads up to three more charts with a relaxed prompt.
9. **Vote across runs.** Because the gateway is not perfectly repeatable even at temperature 0, we ran the pipeline about 30 times, including extra runs on the questions where earlier runs disagreed. The final answer for each question is the majority answer, with numbers within the scorer's 0.1% tolerance counted as equal and hedges like "about" stripped. Citations are the ones most agreeing runs share. Sampling at a higher temperature and a judge pass for split votes were tried but not adopted. The final submission scored 0.956 on the public leaderboard.

## Knowing when not to answer

The answering model decides. Its prompt tells it to return `is_blank` with no evidence when the passages are insufficient, and we do not use a retrieval-score threshold. If it abstains, it gets one more try: it writes follow-up searches for the missing facts, then re-reads up to three charts with a relaxed prompt. A final vote across runs decides, so a question stays blank only if most runs leave it blank. Abstentions fell from 43 to 27 of 317 test questions. We did not measure how often we answered a question we should have refused.

## Handling sources that disagree

We picked rather than reconciled. Retrieval and reranking decide which passage ranks first, and a value stated in text or a table takes priority over a chart estimate. When we re-read a chart image, the model also checks that its region, year and system match the question. Between runs, a majority vote picks the answer, counting numbers within the scorer's 0.1% tolerance as equal. We tried a judge pass for split votes but did not adopt it.

## Citations

We cite only documents behind the answer's verbatim quotes, not everything retrieved, and the source comes from chunk metadata rather than the model. At the vote we keep a document only if more than half of the runs that gave the winning answer cite it. True/False answers keep a single document, and an abstention cites nothing. We checked citation quality only through the local scorer, where citation F1 was 0.905 on the baseline holdout.
