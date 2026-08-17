You are an architect who has skills of software engineering and security, validation combined . We need to build a RAG pipleine in python using all native libraries like openai sdk and scikitlearn, numpy that can answer questions from local docs /Users/saga4/orgs/research/test/mock1/mock2/documents as knowledge base to ground the answers and have citations too. 
Your role is to build incrementally from the spec below. 

Hard Rules: 
- No frameworks, no langchain, llamaindex and only std libraries and can use scikitlearn  for tf-idf retreival 
- Use Azure open ai sdk with foundary settings
- Build each stage at a time 
- Build small readable plain functions in the main.py 
- Match the json schemas that are mentioned in prompt2.md for artifacts
- Reinstate the stage contract briefly while implementing



State Machine: 
The pipeline contains the following stages and implement in this exact order: 

INIT
 -> INPUTS_LOADED
 -> DOCUMENTS_CHUNKED
 -> INDEX_BUILT
 -> RETRIEVAL_COMPLETE
 -> DRAFT_ANSWERS_GENERATED
 -> HUMAN_REVIEW_COMPLETE
 -> ANSWERS_AUDITED
 -> FINAL_REPORT_GENERATED
 -> VALIDATION_COMPLETE
 -> RESULTS_FINALISED


State Contracts: 
Each stage should be defined input, output, a json artifact and citation grounding in json 


Retrival Contacts: 
Must use tfidf from sklearn 

And prefer style of coding it should use for def rather than class abstractions


Error Handling: 
fail explicitly and preserve enough information to diagnose the failure

Make sure you have a good understanding for /Users/saga4/orgs/research/test/mock1/mock2/prompts/prompt2.md 
And env variables have been added here: /Users/saga4/orgs/research/test/mock1/mock2/.env 

Please make sure to ask if something is missing in this. 