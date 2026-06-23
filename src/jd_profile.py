"""
Job Description profile — extracted requirements for the Senior AI Engineer role.
Hard-coded so ranking is fully offline (no LLM API calls at runtime).
"""

JD_TEXT = """
Senior AI Engineer Founding Team Redrob AI Series A. Pune Noida India Hybrid 5 to 9 years experience.

Own the intelligence layer ranking retrieval matching systems for recruiting platform.
Ship v2 ranking system embeddings hybrid retrieval LLM reranking.
Set up evaluation infrastructure offline benchmarks online AB testing recruiter feedback loops.
Mentor next round hires grow team 4 to 12 engineers.

HARD REQUIREMENTS production experience:
embeddings based retrieval sentence transformers BGE E5 OpenAI embeddings deployed real users
vector database hybrid search Pinecone Qdrant Weaviate Milvus FAISS Elasticsearch OpenSearch production operational experience
strong Python code quality matters
evaluation frameworks ranking systems NDCG MRR MAP AB testing offline online correlation
product company experience not pure consulting services
shipped end to end ranking search recommendation system real users meaningful scale
NLP natural language processing information retrieval background not primarily computer vision speech robotics
must write code not pure architect tech lead role

IDEAL CANDIDATE PROFILE:
6 to 8 years total experience 4 to 5 years applied ML AI roles product companies not pure services
shipped at least one end to end ranking search recommendation system real users at scale
strong opinions retrieval hybrid dense evaluation offline online LLM integration fine-tune vs prompt
located in or willing to relocate Noida Pune Hyderabad Mumbai Delhi NCR India
active on platform in job market
startup product company experience Series A B C stage preferred
scrappy product engineering attitude ship working ranker week even suboptimal ML learn from users

PREFERRED SKILLS:
LLM fine-tuning LoRA QLoRA PEFT
learning to rank XGBoost neural LTR
HR tech recruiting marketplace domain experience
distributed systems large scale inference optimization
open source contributions AI ML space
PyTorch transformers huggingface sentence-transformers

EXPLICIT DISQUALIFIERS:
pure research academic background no production deployment
AI experience only via LangChain tutorials under 12 months no pre-LLM ML
senior engineer not writing production code 18 months moved to architecture tech lead only
entire career consulting firms TCS Infosys Wipro Accenture Cognizant Capgemini no product company
primary expertise computer vision speech robotics without NLP IR
only closed source work 5 plus years no external validation
title chaser company hop every 1.5 years for promotion
"""

# Skills that are REQUIRED for this role
REQUIRED_SKILLS = [
    # Embedding / retrieval — core
    "embeddings", "sentence transformers", "sentence-transformers", "semantic search",
    "vector search", "dense retrieval", "bge", "e5", "text embeddings",
    "openai embeddings", "embedding",
    # Vector DB / hybrid search — core
    "faiss", "pinecone", "qdrant", "weaviate", "milvus", "elasticsearch",
    "opensearch", "vector database", "hybrid search", "pgvector", "annoy",
    # Ranking / IR — core
    "ranking", "information retrieval", "bm25", "ndcg", "mrr", "map",
    "learning to rank", "reranking", "retrieval", "search",
    # LLM / NLP — core
    "llm", "large language model", "transformer", "bert", "nlp",
    "natural language processing", "rag", "retrieval augmented",
    "fine-tuning", "fine tuning", "lora", "qlora", "peft",
    # Evaluation
    "a/b testing", "ab testing", "evaluation", "offline evaluation",
    # Python
    "python",
    # Recommendation (close proxy for ranking systems)
    "recommendation", "recommendation systems", "recommendation system",
]

PREFERRED_SKILLS = [
    "lora", "qlora", "peft", "fine-tuning", "fine tuning",
    "xgboost", "learning to rank", "hr tech", "recruiting", "marketplace",
    "distributed systems", "inference optimization", "open source",
    "pytorch", "tensorflow", "huggingface", "hugging face",
    "langchain", "sentence-transformers",
]

# Consulting companies — negative signal if entire career spent here
CONSULTING_COMPANIES = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "tech mahindra", "hexaware",
    "mphasis", "l&t infotech", "ltimindtree", "mindtree", "persistent",
    "coforge", "niit technologies", "genpact",
}

# CV/Speech/Robotics primary expertise — negative signal
CV_SPEECH_KEYWORDS = [
    "computer vision", "image classification", "object detection",
    "speech recognition", "speech synthesis", "tts", "asr",
    "robotics", "autonomous driving", "lidar", "point cloud",
    "image segmentation", "face recognition", "ocr",
]

# NLP/IR keywords — positive signal
NLP_IR_KEYWORDS = [
    "nlp", "natural language", "information retrieval", "search", "ranking",
    "retrieval", "text", "language model", "embedding", "ner", "sentiment",
    "semantic", "vector", "recommendation", "query", "index",
]

# Product companies — positive signal (Indian startup/tech ecosystem)
PRODUCT_COMPANIES = {
    "google", "microsoft", "amazon", "meta", "apple", "netflix", "uber",
    "linkedin", "salesforce", "zomato", "swiggy", "flipkart", "paytm",
    "phonepe", "cred", "razorpay", "meesho", "nykaa", "dream11",
    "unacademy", "byjus", "freshworks", "zoho", "ola", "rapido",
    "policybazaar", "lenskart", "zepto", "blinkit", "groww",
    "sarvam", "krutrim", "haptik", "yellow.ai", "verloop",
    "rephrase", "mad street den", "aganitha", "wysa", "saarthi",
    "locobuzz", "vedantu", "upgrad", "inmobi", "sharechat",
    "gojek", "grab", "shopee", "tokopedia",
}

# Target locations
TARGET_LOCATIONS = {
    "pune", "noida", "hyderabad", "mumbai", "delhi", "bangalore",
    "bengaluru", "chennai", "gurgaon", "gurugram", "india",
    "new delhi", "ncr",
}