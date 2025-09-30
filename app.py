import streamlit as st
import os
import numpy as np
import pandas as pd
import regex as re
import json
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import hashlib
from supabase import create_client, Client

# Set environment variables for cache
os.environ['HOME'] = '/app'
os.environ['HF_HOME'] = '/app/cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/app/cache/huggingface'

# Initialize Supabase client
@st.cache_resource
def init_supabase():
    url = os.environ.get("SUPA_URL")
    key = os.environ.get("SUPA_KEY")
    if not url or not key:
        st.error("SUPA_URL and SUPA_KEY must be set in Hugging Face Secrets.")
        st.stop()
    try:
        client = create_client(url, key)
        # Test connection
        client.table('reports').select('count').limit(1).execute()
        st.success("Supabase connected.")
        return client
    except Exception as e:
        st.error(f"Supabase connection failed: {str(e)}")
        st.stop()

supabase: Client = init_supabase()

# Create directories
os.makedirs('/app/uploads', exist_ok=True)
os.makedirs('/app/cache/huggingface', exist_ok=True)

# Load models with debug
@st.cache_resource
def load_models():
    with st.spinner("Loading models (may take 10-20 mins first time)..."):
        try:
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
            st.info("Embedder loaded.")
            generator = pipeline("text2text-generation", model="google/flan-t5-large")
            st.info("Generator loaded.")
            classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
            st.info("Classifier loaded.")
            ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
            st.info("NER loaded.")
            st.success("Models loaded successfully.")
            return embedder, generator, classifier, ner
        except Exception as e:
            st.error(f"Model load failed: {str(e)}")
            st.stop()

embedder, generator, classifier, ner = load_models()

# Text cleaning for reports PDFs
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'\\[a-zA-Z]+(\{[^\}]+\})?', '', text)  # Remove LaTeX
    text = re.sub(r'\$\$[\s\S]*?\$\$', '', text)  # Remove math blocks
    text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
    return text.strip()

# Generate content hash for deduplication
def generate_content_hash(text):
    return hashlib.md5(text.encode()).hexdigest()

# Heuristic title extraction from text
def extract_title_from_text(full_text):
    full_text = clean_text(full_text)
    pattern = r'(?i)(title\s*:\s*|title\s+)([^\n]{5,200})'
    match = re.search(pattern, full_text[:2000])
    if match:
        return match.group(2).strip().replace('\n', ' ')
    lines = full_text.split('\n')
    for line in lines[:10]:
        line = line.strip()
        if len(line) > 10 and (line.isupper() or re.match(r'^[A-Z][^.!?]{10,}$', line)):
            return line
    return "Unknown Title"

# Abstract extraction
def extract_abstract(full_text):
    abstract = "Not found"
    pattern = r'(?i)(?:abstract|summary|executive summary)[:\s]*([\s\S]*?)(?=(?i)\n\s*(introduction|methods|results|discussion|1\.|chapter\s+\d+|references|keywords|$))'
    match = re.search(pattern, full_text)
    if match:
        abstract = match.group(1).strip()[:2000]
    else:
        lines = full_text.split('\n')
        content = ""
        skip_metadata = True
        for line in lines:
            if skip_metadata and re.match(r'(?i)(title|author|date|keywords):', line):
                continue
            skip_metadata = False
            content += line + " "
            if len(content.split()) > 1000:
                break
        abstract = content.strip()[:2000] or "Not found"
    return abstract

# Custom summarization
def custom_summarize(text, embedder, max_sentences=3):
    if len(text) < 50:
        return "Text too short to summarize."
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if not sentences:
        return "No valid sentences for summarization."
    
    sent_embeddings = embedder.encode(sentences)
    doc_embedding = embedder.encode(text)
    scores = util.cos_sim(sent_embeddings, doc_embedding).flatten()
    ranked = sorted(zip(scores, sentences), reverse=True)
    summary = " ".join([sent for _, sent in ranked[:max_sentences]])
    return summary[:500] or "Summary could not be generated."

# Improved highlight_keyword with enhanced phrase matching
def highlight_keyword(full_text, abstract, prompt, embedder):
    if not prompt:
        return "No prompt provided."
    if not full_text and not abstract:
        return "No text available."

    text_to_search = full_text if full_text else abstract
    stop_words = {'what', 'are', 'on', 'in', 'the', 'a', 'an', 'is', 'to', 'for', 'about', 'summarize', 'reports'}
    keywords = [word.lower() for word in prompt.split() if word.lower() not in stop_words and len(word) > 3]
    if not keywords:
        keywords = [prompt.lower()]

    best_match = ""
    # Search in the first 5000 chars to avoid performance issues with huge texts
    search_area = text_to_search[:5000] 
    
    # 1. Exact phrase match
    if re.search(rf'\b{re.escape(prompt)}\b', search_area, re.IGNORECASE):
        best_match = re.sub(rf'\b{re.escape(prompt)}\b', r'**' + prompt + '**', search_area, flags=re.IGNORECASE)
    else:
        sentences = re.split(r'(?<=[.!?])\s+', search_area.strip())
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

        # 2. Keyword count match
        best_score = 0
        best_sentence = ""
        for sentence in sentences:
            match_count = sum(len(re.findall(rf'\b{re.escape(keyword)}\b', sentence, re.IGNORECASE)) for keyword in keywords)
            if match_count > best_score:
                best_score = match_count
                best_sentence = sentence

        if best_sentence:
            best_match = best_sentence
            for keyword in keywords:
                best_match = re.sub(rf'\b{re.escape(keyword)}\b', r'**' + keyword + '**', best_match, flags=re.IGNORECASE)
        else:
            # 3. Semantic fallback
            if sentences:
                sent_embeddings = embedder.encode(sentences)
                prompt_embedding = embedder.encode(prompt)
                scores = util.cos_sim(sent_embeddings, prompt_embedding).flatten()
                best_idx = scores.argmax()
                best_match = sentences[best_idx]

    return best_match[:300] + "..." if len(best_match) > 300 else best_match

# Generate custom ID based on category and chronological order
def generate_custom_id(category, supabase):
    prefix_map = {
        "Thesis": "TH",
        "PhD": "PHD",
        "DEPPP": "D"
    }
    prefix = prefix_map.get(category, "TH")  # Default to TH if category invalid
    try:
        response = supabase.table('reports').select('custom_id').order('custom_id', desc=True).limit(1).execute()
        last_id = response.data[0]['custom_id'] if response.data else None
        if last_id and last_id.startswith(prefix):
            num = int(last_id.replace(prefix, "")) + 1
        else:
            num = 1
        return f"{prefix}{num:03d}"
    except Exception as e:
        st.warning(f"Error generating custom ID: {str(e)}. Using default.")
        return f"{prefix}001"

# App UI with tabs
st.title("Report Management System")

tab1, tab2, tab3, tab4 = st.tabs(["Upload Report", "View Database", "RAG Chat & Analysis", "Admin View"])

with tab1:
    st.header("Upload Report PDF(s)")
    category = st.selectbox("Select Report Category", ["Thesis", "PhD", "DEPPP"])
    uploaded_files = st.file_uploader("Choose PDF file(s)", type="pdf", accept_multiple_files=True)

    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.info(f"Processing file: {uploaded_file.name}")
            file_path = os.path.join("/app/uploads", uploaded_file.name)
            try:
                # Save file locally
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.success(f"File '{uploaded_file.name}' saved to {file_path}")
            except Exception as e:
                st.error(f"Failed to save file '{uploaded_file.name}': {str(e)}")
                continue
            
            try:
                reader = PdfReader(file_path)
                metadata = reader.metadata
                
                full_text = ""
                page_count = len(reader.pages)
                for i, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        full_text += page_text + "\n"
                    else:
                        st.warning(f"No text on page {i+1}/{page_count} for '{uploaded_file.name}'. PDF may be image-based.")
                
                if not full_text.strip():
                    st.error(f"No text could be extracted from '{uploaded_file.name}'. Classified as Physical Book.")
                    full_text = ""
                
                full_text_cleaned = clean_text(full_text)
                st.info(f"Extracted text length for '{uploaded_file.name}': {len(full_text_cleaned)} characters\nFirst 100 chars: {full_text_cleaned[:100]}...")
                
                title = metadata.get('/Title', None)
                if not title or title == "Unknown Title":
                    title = extract_title_from_text(full_text_cleaned)
                publisher = metadata.get('/Producer', metadata.get('/Creator', "Unknown Publisher"))
                
                abstract = extract_abstract(full_text_cleaned)
                if abstract == "Not found":
                    st.warning(f"Could not detect abstract for '{uploaded_file.name}'. Using first 1000 words as fallback.")
                
                summary = custom_summarize(abstract, embedder)
                if summary.startswith("Text too short") or summary.startswith("No valid sentences"):
                    st.warning(f"Summarization failed for '{uploaded_file.name}': {summary}. Using raw abstract.")
                    summary = abstract[:150]
                
                candidate_labels = ["Science", "Technology", "Medicine", "Social Sciences", "Engineering", "Other"]
                class_result = {"labels": ["Other"], "scores": [0.0]}
                if len(abstract) > 20:
                    try:
                        class_result = classifier(abstract, candidate_labels)
                    except Exception as e:
                        st.warning(f"Classification failed for '{uploaded_file.name}': {str(e)}. Defaulting to 'Other'.")
                classification = {
                    "top_label": class_result['labels'][0],
                    "score": class_result['scores'][0],
                    "all_scores": dict(zip(class_result['labels'], class_result['scores']))
                }
                
                entities = []
                if len(abstract) > 20:
                    try:
                        entities = ner(abstract)
                        entities = [ent for ent in entities if isinstance(ent, dict) and 'entity' in ent]
                    except Exception as e:
                        st.warning(f"NER failed for '{uploaded_file.name}': {str(e)}. Skipping entity detection.")
                entities_json = [{"entity": ent.get('entity', 'Unknown'), "word": ent.get('word', ''), "score": ent.get('score', 0.0)} for ent in entities]
                
                chunks = [full_text_cleaned[i:i+1000] for i in range(0, len(full_text_cleaned), 1000)]
                if not chunks and full_text_cleaned:
                    chunks = [full_text_cleaned[:1000]] 
                if not chunks:
                    st.warning(f"No content for embedding in '{uploaded_file.name}'.")
                    continue
                
                chunk_embeddings = embedder.encode(chunks)
                embedding = np.mean(chunk_embeddings, axis=0).tolist() 
                
                content_hash = generate_content_hash(abstract + summary)
                custom_id = generate_custom_id(category, supabase)
                
                st.subheader(f"Extracted Details for '{uploaded_file.name}'")
                st.write(f"**Custom ID:** {custom_id}")
                st.write(f"**Title:** {title}")
                st.write(f"**Publisher:** {publisher}")
                st.write(f"**Abstract:** {abstract[:500]}...")
                st.write(f"**Analysis (Summary):** {summary}")
                st.write(f"**Classification:** {class_result['labels'][0]}")
                st.write(f"**Detected Entities:** {entities[:3] if entities else 'None'}...")
                
                # Auto-save to database
                try:
                    # Check for duplicates
                    response = supabase.table('reports').select('custom_id').eq('content_hash', content_hash).execute()
                    if response.data:
                        st.warning(f"Report '{uploaded_file.name}' is a duplicate and was not saved.")
                    else:
                        # Insert into Supabase
                        data = {
                            "custom_id": custom_id,
                            "title": title,
                            "publisher": publisher,
                            "abstract": abstract,
                            "analysis": summary,
                            "classification": classification,
                            "entities": entities_json,
                            "embedding": embedding,
                            "content_hash": content_hash,
                            "file_path": file_path if full_text.strip() else None, 
                            "full_text": full_text_cleaned
                        }
                        supabase.table('reports').insert(data).execute()
                        st.success(f"Report '{uploaded_file.name}' saved to Supabase successfully!")
                except Exception as e:
                    st.error(f"Failed to save '{uploaded_file.name}' to Supabase: {str(e)}")
            
            except Exception as e:
                st.error(f"Error processing PDF '{uploaded_file.name}': {str(e)}")

with tab2:
    st.header("View Collected Reports Database")
    try:
        response = supabase.table('reports').select('custom_id', 'title', 'publisher', 'abstract', 'analysis', 'classification', 'entities', 'file_path', 'content_hash').order('custom_id', desc=True).execute()
        df = pd.DataFrame(response.data)
        if not df.empty:
            df['classification'] = df['classification'].apply(lambda x: x.get('top_label', 'N/A') if isinstance(x, dict) else 'N/A')
            edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True)
            st.dataframe(edited_df)
            
            if st.button("Delete Selected Rows"):
                selected = st.multiselect("Select rows to delete by Custom ID", df['custom_id'].tolist())
                for sid in selected:
                    try:
                        # Find file path to delete local file if it exists
                        file_to_delete_response = supabase.table('reports').select('file_path').eq('custom_id', sid).single().execute()
                        file_path_to_delete = file_to_delete_response.data.get('file_path')
                        
                        # Delete from Supabase
                        supabase.table('reports').delete().eq('custom_id', sid).execute()
                        
                        # Delete local file
                        if file_path_to_delete and os.path.exists(file_path_to_delete):
                            os.remove(file_path_to_delete)
                            st.info(f"Deleted local file for report ID {sid}.")
                            
                    except Exception as e:
                        st.error(f"Failed to delete report ID {sid}: {str(e)}")
                st.success(f"Deleted {len(selected)} reports. Refresh to see changes.")
                st.rerun() 
        else:
            st.info("No reports in the database yet. Upload some via the Upload tab!")
    except Exception as e:
        st.error(f"Error loading database: {str(e)}")

with tab3:
    st.header("RAG Chat: Analyze and Retrieve from Collected Reports")
    st.info("Ask questions about your reports (e.g., 'Summarize reports on AI' or 'Find reports with Road Transport Act 1987')")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"], unsafe_allow_html=True)
    
    if prompt := st.chat_input("Enter your prompt"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        try:
            query_embedding = embedder.encode(prompt)
            response = supabase.table('reports').select('custom_id', 'title', 'publisher', 'abstract', 'analysis', 'classification', 'entities', 'embedding', 'file_path', 'full_text').execute()
            rows = response.data
            
            if rows:
                results = []
                for row in rows:
                    try:
                        embedding_list = json.loads(row['embedding'])
                        db_embedding = np.array(embedding_list, dtype=np.float32)
                        
                        similarity = util.cos_sim(query_embedding, db_embedding)[0][0].item()
                        if similarity > 0.1:  # Adjustable threshold
                            results.append((similarity, row))
                    except Exception as e:
                        st.warning(f"Skipping report ID {row.get('custom_id', 'Unknown')} due to invalid embedding: {str(e)}")
                        continue
                
                if not results:
                    response_content = "No relevant reports found for the query."
                    with st.chat_message("assistant"):
                        st.info(response_content)
                    st.session_state.messages.append({"role": "assistant", "content": response_content})
                else:
                    results.sort(key=lambda x: x[0], reverse=True)
                    top_results = results[:3]
                    
                    table_data = []
                    
                    st.subheader("Relevant Reports:")
                    
                    for score, row in top_results:
                        class_dict = row['classification'] if isinstance(row['classification'], dict) else {}
                        full_text = row.get('full_text', '') 
                        abstract = row.get('abstract', '')   
                        
                        file_status = "Physical Book / File Missing"

                        col1, col2 = st.columns([0.7, 0.3])
                        
                        with col1:
                            st.markdown(f"**{row['title']}** (ID: {row['custom_id']})")

                        if row['file_path'] and os.path.exists(row['file_path']):
                            try:
                                with open(row['file_path'], "rb") as f:
                                    pdf_data = f.read()
                                
                                with col2:
                                    st.download_button(
                                        label="⬇️ Download PDF",
                                        data=pdf_data,
                                        file_name=os.path.basename(row['file_path']),
                                        mime="application/pdf",
                                        key=f"download_{row['custom_id']}",
                                        use_container_width=True
                                    )
                                file_status = "PDF Available"
                            except Exception as dl_e:
                                with col2:
                                    st.warning("Download error")
                                st.warning(f"Could not prepare download for {row['title']}: {str(dl_e)}")
                                
                        st.divider()

                        highlighted_snippet = highlight_keyword(full_text, abstract, prompt, embedder)
                        table_data.append({
                            "ID": row['custom_id'],
                            "Title": row['title'],
                            "Publisher": row['publisher'],
                            "Classification": class_dict.get('top_label', 'N/A'),
                            "Format": file_status,
                            "Relevant Snippet": highlighted_snippet
                        })
                    
                    st.subheader("Contextual Summary:")
                    
                    if not table_data:
                        response_content = f"No reports matched the prompt '{prompt}' with available snippets."
                        with st.chat_message("assistant"):
                            st.warning(response_content)
                    else:
                        st.table(pd.DataFrame(table_data).style.set_properties(**{
                            'font-size': '12px',
                            'text-align': 'left'
                        }).set_table_styles([
                            {'selector': 'th', 'props': [('font-size', '12px'), ('text-align', 'left')]},
                            {'selector': 'td', 'props': [('padding', '5px')]}
                        ]))
                    
                        context = "\n".join([f"Title: {d['Title']}\nClassification: {d['Classification']}\nSnippet: {d['Relevant Snippet']}" for d in table_data])
                        rag_prompt = f"Based on these reports:\n{context}\n\nQuestion: {prompt}\nAnswer concisely, citing titles and classifications:"
                        with st.chat_message("assistant"):
                            with st.spinner("Generating response..."):
                                response_content = generator(rag_prompt, max_new_tokens=200, do_sample=True, temperature=0.7)[0]['generated_text']
                                st.markdown(response_content, unsafe_allow_html=True)
                    
                    st.session_state.messages.append({"role": "assistant", "content": response_content})
            else:
                response_content = "No reports found. Upload some first!"
                with st.chat_message("assistant"):
                    st.info(response_content)
                st.session_state.messages.append({"role": "assistant", "content": response_content})
        
        except Exception as e:
            error_msg = f"Error during retrieval: {str(e)}"
            with st.chat_message("assistant"):
                st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})

with tab4:
    st.header("Admin View: Classification Details")
    password = st.text_input("Enter admin password", type="password")
    ADMIN_PASSWORD = "admin123"
    if password == ADMIN_PASSWORD:
        try:
            response = supabase.table('reports').select('custom_id', 'title', 'classification', 'embedding').execute()
            df = pd.DataFrame(response.data)
            if not df.empty:
                df['top_label'] = df['classification'].apply(lambda x: x.get('top_label', 'N/A') if isinstance(x, dict) else 'N/A')
                df['score'] = df['classification'].apply(lambda x: f"{x.get('score', 0):.2f}" if isinstance(x, dict) else '0.00')
                df['all_scores'] = df['classification'].apply(lambda x: json.dumps(x.get('all_scores', {}), indent=2) if isinstance(x, dict) else '{}')
                st.dataframe(df[['custom_id', 'title', 'top_label', 'score', 'all_scores']])
            else:
                st.info("No reports in the database yet.")
        except Exception as e:
            st.error(f"Error loading admin data: {str(e)}")
    else:
        st.warning("Enter the correct admin password to view classification details.")