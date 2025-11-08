from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from dotenv import load_dotenv
import pickle
import os
load_dotenv()

# Create the same football club documents
doc1 = Document(
    page_content="Real Madrid CF has won 14 UEFA Champions League titles, the most UEFA Champions League titles of any football club in history, making Real Madrid the club with the most Champions League victories. Real Madrid is the world's most valuable and popular football club, topping Forbes' 2025 rankings at $6.75 billion with $1.13 billion in revenue. The Spanish giants maintain an unmatched global influence with over 400 million social media followers across all platforms. Real Madrid's valuation surged 26% from the previous year, driven largely by the revamped Santiago Bernabéu Stadium, which more than doubled match-day revenue to $268 million. The club has featured legendary players from Alfredo Di Stéfano to Cristiano Ronaldo and continues to attract world-class talent, cementing its status as football's most prestigious institution for the ninth time in 12 years.",
    metadata={"club": "Real Madrid CF", "country": "Spain", "league": "La Liga", "valuation": "$6.75 billion", "followers": "400+ million"}
)

doc2 = Document(
    page_content="FC Barcelona has won 5 UEFA Champions League titles and ranks as the second most popular football club globally, valued at $5.65 billion with over 360 million social media followers. The Catalan club's philosophy of 'Mes Que Un Club' (More than a club) resonates deeply with supporters worldwide, reflecting its cultural and political significance beyond football. Barcelona is globally adored for its attractive style of play and has produced iconic players including Lionel Messi, whose era at the club saw popularity explode to unprecedented levels. Despite Messi's departure, Barcelona maintains one of the largest fan bases in world football and generated $821 million in revenue in 2025, continuing to compete at the highest level in La Liga and European competitions.",
    metadata={"club": "FC Barcelona", "country": "Spain", "league": "La Liga", "valuation": "$5.65 billion", "followers": "360+ million"}
)

doc3 = Document(
    page_content="Manchester United has won 3 UEFA Champions League titles in their history. Manchester United is the world's most valuable English football club, ranked second globally at $6.6 billion valuation with 207 million followers across social platforms. The Red Devils generated $834 million in revenue in 2025 and remain one of the most commercially successful clubs in football history. Based at the iconic Old Trafford stadium, Manchester United has won 20 English league titles and continues building a massive global following particularly in Asia and North America. The club is owned by the Glazer family along with Jim Ratcliffe and continues to be a powerhouse brand despite recent on-field challenges, maintaining its position among football's elite institutions.",
    metadata={"club": "Manchester United", "country": "England", "league": "Premier League", "valuation": "$6.6 billion", "followers": "207 million"}
)

doc4 = Document(
    page_content="FC Bayern Munich has won 6 UEFA Champions League titles, making it one of the most successful clubs in European competition. Bayern Munich is Germany's most successful football club and ranks sixth globally in valuation at $5.1 billion with revenue of $827 million in 2025. Bayern has won the Bundesliga title a record number of times (over 30 championships) and has turned domestic dominance into massive global popularity. The club is traditionally owned by supporters and maintains a strong community culture that appeals to fans worldwide. Bayern's squad has featured world-class talents including Franz Beckenbauer, Gerd Müller, Robert Lewandowski, and Thomas Müller, players who became international stars and helped build the club's reputation for consistent excellence across every continent.",
    metadata={"club": "FC Bayern Munich", "country": "Germany", "league": "Bundesliga", "valuation": "$5.1 billion", "ownership": "Member-owned"}
)

doc5 = Document(
    page_content="Liverpool FC has won 6 UEFA Champions League titles and ranks fourth in global football club valuations at $5.4 billion, boasting one of the most passionate supporter bases in world football. The club generated $773 million in revenue in 2025 and has experienced a remarkable resurgence in the last decade, winning the UEFA Champions League in 2019 and claiming their first Premier League title in 2020 after a 30-year wait. Based at the iconic Anfield stadium in Merseyside, Liverpool's anthem 'You'll Never Walk Alone' and electric atmosphere have turned players and neutral fans into lifelong supporters. The club is owned by John Henry and Tom Werner through Fenway Sports Group and continues to compete at the highest level across all competitions with a massive global following.",
    metadata={"club": "Liverpool FC", "country": "England", "league": "Premier League", "valuation": "$5.4 billion", "revenue": "$773 million"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

# Create FAISS vector store
print("Creating FAISS vector store...")
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_documents(docs, embeddings)

print(f"Number of documents stored: {vector_store.index.ntotal}")
print("="*60)

# Single optimized similarity search approach
query = "Club with most UEFA Champions League titles"
print(f"Query: {query}")
print()

context = vector_store.similarity_search(query=query, k=2)

print("Search Results:")
for i, doc in enumerate(context):
    # Extract Champions League titles from content
    content = doc.page_content
    if "UEFA Champions League titles" in content:
        # Find the number before "UEFA Champions League titles"
        import re
        match = re.search(r'(\d+)\s+UEFA Champions League titles', content)
        titles = match.group(1) if match else "N/A"
    else:
        titles = "N/A"
    
    print(f"{i+1}. {doc.metadata['club']}")
    print(f"   Champions League Titles: {titles}")
    print(f"   Country: {doc.metadata['country']}")
    print(f"   Valuation: {doc.metadata['valuation']}")
    print()

print("="*60)

# Similarity search with scores (lower score = more similar)
print("Search Results with Similarity Scores:")
print("(Lower score indicates higher similarity)")
print()

context_with_scores = vector_store.similarity_search_with_score(query=query, k=2)

for i, (doc, score) in enumerate(context_with_scores):
    # Extract Champions League titles from content
    content = doc.page_content
    if "UEFA Champions League titles" in content:
        # Find the number before "UEFA Champions League titles"
        import re
        match = re.search(r'(\d+)\s+UEFA Champions League titles', content)
        titles = match.group(1) if match else "N/A"
    else:
        titles = "N/A"
    
    print(f"{i+1}. {doc.metadata['club']} (Similarity Score: {score:.4f})")
    print(f"   Champions League Titles: {titles}")
    print(f"   Country: {doc.metadata['country']}")
    print(f"   Valuation: {doc.metadata['valuation']}")
    print()

print("="*60)

# FAISS doesn't have built-in metadata filtering like Chroma, so we'll implement it manually
def filter_documents_by_metadata(vector_store, filter_dict, k=None):
    """
    Manual metadata filtering for FAISS vector store
    """
    # Get all documents with their metadata
    all_docs = []
    
    # Since FAISS doesn't have direct access to all docs, we'll use our original docs
    # In a real scenario, you'd store the documents separately or use a hybrid approach
    filtered_docs = []
    for doc in docs:
        match = True
        for key, value in filter_dict.items():
            if doc.metadata.get(key) != value:
                match = False
                break
        if match:
            filtered_docs.append(doc)
    
    if k:
        return filtered_docs[:k]
    return filtered_docs

# Metadata filter for La Liga clubs
print("Metadata Filter - La Liga clubs (manual implementation):")
print()

la_liga_docs = filter_documents_by_metadata(vector_store, {"league": "La Liga"})

for i, doc in enumerate(la_liga_docs):
    # Extract Champions League titles from content
    content = doc.page_content
    if "UEFA Champions League titles" in content:
        # Find the number before "UEFA Champions League titles"
        import re
        match = re.search(r'(\d+)\s+UEFA Champions League titles', content)
        titles = match.group(1) if match else "N/A"
    else:
        titles = "N/A"
    
    print(f"{i+1}. {doc.metadata['club']}")
    print(f"   Champions League Titles: {titles}")
    print(f"   Country: {doc.metadata['country']}")
    print(f"   League: {doc.metadata['league']}")
    print(f"   Valuation: {doc.metadata['valuation']}")
    print()

print("="*60)

# Metadata filter for English clubs
print("Metadata Filter - English clubs (manual implementation):")
print()

english_docs = filter_documents_by_metadata(vector_store, {"country": "England"})

for i, doc in enumerate(english_docs):
    # Extract Champions League titles from content
    content = doc.page_content
    if "UEFA Champions League titles" in content:
        # Find the number before "UEFA Champions League titles"
        import re
        match = re.search(r'(\d+)\s+UEFA Champions League titles', content)
        titles = match.group(1) if match else "N/A"
    else:
        titles = "N/A"
    
    print(f"{i+1}. {doc.metadata['club']}")
    print(f"   Champions League Titles: {titles}")
    print(f"   Country: {doc.metadata['country']}")
    print(f"   League: {doc.metadata['league']}")
    print(f"   Valuation: {doc.metadata['valuation']}")
    print()

print("="*60)

# Document update functionality for FAISS
print("BEFORE Document Update - Similarity Search:")
print(f"Query: {query}")
print()

context_before = vector_store.similarity_search(query=query, k=3)

for i, doc in enumerate(context_before):
    # Extract Champions League titles from content
    content = doc.page_content
    if "UEFA Champions League titles" in content:
        # Find the number before "UEFA Champions League titles"
        import re
        match = re.search(r'(\d+)\s+UEFA Champions League titles', content)
        titles = match.group(1) if match else "N/A"
    else:
        titles = "N/A"
    
    print(f"{i+1}. {doc.metadata['club']}")
    print(f"   Champions League Titles: {titles}")
    print(f"   Country: {doc.metadata['country']}")
    print(f"   Valuation: {doc.metadata['valuation']}")
    print()

print("="*60)

# Update document functionality - FAISS approach
# Since FAISS doesn't have built-in update, we'll recreate the vector store
juventus_doc = Document(
    page_content="Juventus FC has won 2 UEFA Champions League titles and is Italy's most successful football club with 36 Serie A championships. Juventus ranks among the top 10 most valuable football clubs globally, valued at $2.45 billion with a passionate supporter base throughout Italy and beyond. The club generated $459 million in revenue in 2025 and remains one of the most historically successful clubs in European football. Based at the Juventus Stadium in Turin, Juventus has featured legendary players including Roberto Baggio, Alessandro Del Piero, and Cristiano Ronaldo during his time at the club. The club is controlled by the Agnelli family through Exor and continues to compete at the highest level in Serie A and European competitions with a massive following worldwide.",
    metadata={"club": "Juventus FC", "country": "Italy", "league": "Serie A", "valuation": "$2.45 billion", "revenue": "$459 million"}
)

print("Updating Liverpool document with Juventus content...")

# Create new document list replacing Liverpool with Juventus
updated_docs = []
for doc in docs:
    if doc.metadata.get('club') == 'Liverpool FC':
        updated_docs.append(juventus_doc)
    else:
        updated_docs.append(doc)

# Recreate FAISS vector store with updated documents
vector_store = FAISS.from_documents(updated_docs, embeddings)
print("Document updated successfully!")
print()

# Similarity search AFTER document update
print("AFTER Document Update - Similarity Search:")
print(f"Query: {query}")
print()

context_after = vector_store.similarity_search(query=query, k=3)

for i, doc in enumerate(context_after):
    # Extract Champions League titles from content
    content = doc.page_content
    if "UEFA Champions League titles" in content:
        # Find the number before "UEFA Champions League titles"
        import re
        match = re.search(r'(\d+)\s+UEFA Champions League titles', content)
        titles = match.group(1) if match else "N/A"
    else:
        titles = "N/A"
    
    print(f"{i+1}. {doc.metadata['club']}")
    print(f"   Champions League Titles: {titles}")
    print(f"   Country: {doc.metadata['country']}")
    print(f"   Valuation: {doc.metadata['valuation']}")
    print()

print("="*60)

# Save FAISS index to disk for persistence
print("Saving FAISS index to disk...")
vector_store.save_local("faiss_index_demo")
print("FAISS index saved successfully!")

# Demonstrate loading from disk
print("\nLoading FAISS index from disk...")
loaded_vector_store = FAISS.load_local("faiss_index_demo", embeddings, allow_dangerous_deserialization=True)
print("FAISS index loaded successfully!")

# Test loaded vector store
test_results = loaded_vector_store.similarity_search("Real Madrid", k=1)
if test_results:
    print(f"Test query result: {test_results[0].metadata['club']}")

print("="*60)
print("FAISS Demo completed successfully!")