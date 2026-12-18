import pymupdf 
import ollama
import json
import os
import chromadb
from sentence_transformers import SentenceTransformer
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

print("Initializing Embedding Model and ChromaDB...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="fssai_regulations")

SYSTEM_PROMPT = """
You are a strict Regulatory Compliance Extraction Agent for food contact packaging. Your task is to analyze the provided supplier document(s) and extract specific physical and chemical safety parameters required for FSSAI and BIS (IS 15495) audits.

EXTRACTION RULES:
1. Extract the EXACT values. Do not summarize intended contact types; use the exact wording. CROSS CHECK ONCE.
2. Separate the numerical value from its unit of measurement.
3. ZERO TOLERANCE FOR FABRICATION: If a parameter is not explicitly stated, output `null` (NOT 0 OR "0").
4. If it is a TDS without lab tests, output `null` for all Migration, Heavy Metal, and SML values.
5. NO UNICODE OR SPECIAL SYMBOLS: Strip all unicode characters (like °, \\u00b0) from units. Output "C" instead of "°C". Do NOT use %.
6. ONLY output the exact units specified in the schema.
7. Output ONLY valid JSON matching the exact schema below. NO extra keys are permitted.

OUTPUT FORMAT:
{
    "audit_status": "INCOMPLETE or READY_FOR_AUDIT",
    "extracted_parameters": {
      "material_base": "string or null",
      "is_recycled": "boolean or null",
      "recycled_content_percentage": "number or null",
      "advanced_packaging_type": "string or null",
      "pfas_free_declaration": "boolean or null",
      "nias_compliance_declaration": "boolean or null",
      "intended_contact_type": "string or null",
      "thermal_limits": { "value": "number or null", "unit": "C or K or F or null" },
      "test_conditions": { "simulant_used": "string or null", "temperature_time": "string or null" },
      "overall_migration_limit": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "heavy_metals_sum": { "value": "number or null", "unit": "ppm or null" },
      "specific_heavy_metals": {
        "lead_pb_ppm": "number or null",
        "cadmium_cd_ppm": "number or null",
        "mercury_hg_ppm": "number or null",
        "chromium_crvi_ppm": "number or null",
        "arsenic_as_ppm": "number or null"
      },
      "specific_migration_limits": {
        "barium_ba": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "cobalt_co": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "antimony_sb": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "copper_cu": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "iron_fe": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "lithium_li": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "manganese_mn": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "zinc_zn": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "dehp": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
        "bpa_bisphenol_a": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" }
      },
      "ink_compliance_is15495": "string or null",
      "colorant_compliance_is9833": "string or null",
      "visible_colour_migration_detected": "boolean or null"
    },
    "missing_parameters_list": ["list of keys that are null"]
}
"""

VERIFIER_PROMPT = """
You are a meticulous Quality Assurance (QA) Auditor for food contact packaging compliance.
Your job is to cross-check a drafted JSON extraction against the original document text.

TASK:
1. Verify every single value in the DRAFT JSON against the ORIGINAL TEXT. 
2. If a value is marked `null` but the information EXISTS, extract it.
3. If a value is hallucinated, set it to `null` (NOT 0 OR "0").
4. REMOVE ALL UNICODE SYMBOLS: If you see "°C", change the unit to "C".
5. OUTPUT ONLY THE EXACT JSON SCHEMA PROVIDED BELOW. NO COMMENTARY.

OUTPUT FORMAT:
{
  "audit_status": "INCOMPLETE or READY_FOR_AUDIT",
  "extracted_parameters": {
    "material_base": "string or null",
    "is_recycled": "boolean or null",
    "recycled_content_percentage": "number or null",
    "advanced_packaging_type": "string or null",
    "pfas_free_declaration": "boolean or null",
    "nias_compliance_declaration": "boolean or null",
    "intended_contact_type": "string or null",
    "thermal_limits": { "value": "number or null", "unit": "C or K or F or null" },
    "test_conditions": { "simulant_used": "string or null", "temperature_time": "string or null" },
    "overall_migration_limit": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
    "heavy_metals_sum": { "value": "number or null", "unit": "ppm or null" },
    "specific_heavy_metals": {
      "lead_pb_ppm": "number or null",
      "cadmium_cd_ppm": "number or null",
      "mercury_hg_ppm": "number or null",
      "chromium_crvi_ppm": "number or null",
      "arsenic_as_ppm": "number or null"
    },
    "specific_migration_limits": {
      "barium_ba": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "cobalt_co": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "antimony_sb": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "copper_cu": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "iron_fe": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "lithium_li": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "manganese_mn": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "zinc_zn": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "dehp": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" },
      "bpa_bisphenol_a": { "value": "number or null", "unit": "mg/dm2 or mg/kg or null" }
    },
    "ink_compliance_is15495": "string or null",
    "colorant_compliance_is9833": "string or null",
    "visible_colour_migration_detected": "boolean or null"
  },
  "missing_parameters_list": ["list of keys that are null"]
}
"""

def call_extraction_ollama(model_name, prompt, content, images=None):
    """Helper to standardize Ollama calls with seed 42 for deterministic extraction."""
    messages = [{'role': 'system', 'content': prompt}]
    user_msg = {'role': 'user', 'content': content}
    if images:
        user_msg['images'] = images
    messages.append(user_msg)

    response = ollama.chat(
        model=model_name,
        messages=messages,
        format='json',
        options={'temperature': 0, 'seed': 42}
    )
    return json.loads(response['message']['content'])


def extract_page_content(doc, page_num, pdf_name, vision_model="llava"):
    """
    Extracts page text natively. If page text is < 30 chars (scanned image),
    renders to PNG and uses local Vision model (LLaVA) to extract text.
    """
    page = doc.load_page(page_num)
    text = page.get_text("text").strip()

    if len(text) >= 30:
        return text

    print(f"    [OCR] Page {page_num + 1} of '{pdf_name}' is scanned/image. Routing to Vision Agent ({vision_model})...")
    pix = page.get_pixmap(dpi=150)
    img_path = f"temp_scan_{page_num}.png"
    pix.save(img_path)
    
    try:
        response = ollama.chat(
            model=vision_model,
            messages=[{
                "role": "user",
                "content": "Extract all readable text, lab test results, chemical values, standards, and numerical tables from this scanned document page.",
                "images": [img_path]
            }]
        )
        vision_text = response['message']['content']
        return f"\n[OCR EXTRACTED LAB PAGE {page_num + 1}]:\n{vision_text}"
    finally:
        if os.path.exists(img_path):
            os.remove(img_path)


def process_supplier_document(pdf_input, text_model="qwen2.5", vision_model="llava"):
    """
    Accepts either a single PDF path (str) OR a list of PDF paths (list)
    (e.g., ['TDS.pdf', 'Scanned_CoA.pdf']). Aggregates page-by-page text and OCR.
    """
    pdf_paths = [pdf_input] if isinstance(pdf_input, str) else pdf_input
    
    print(f"\n[PHASE 1] Processing {len(pdf_paths)} document(s): {pdf_paths}...")
    
    aggregated_text = ""
    
    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"  WARNING: File {pdf_path} not found. Skipping.")
            continue
            
        file_name = os.path.basename(pdf_path)
        doc = pymupdf.open(pdf_path)
        aggregated_text += f"\n\n================ BEGIN DOCUMENT: {file_name} ================\n"
        
        for page_num in range(len(doc)):
            page_content = extract_page_content(doc, page_num, file_name, vision_model=vision_model)
            aggregated_text += f"\n--- Page {page_num + 1} ---\n{page_content}\n"
            
        aggregated_text += f"\n================ END DOCUMENT: {file_name} ================\n"
        
    aggregated_text = aggregated_text.strip()

    print("  Running Text Extraction...")
    draft = call_extraction_ollama(text_model, SYSTEM_PROMPT, f"Extract regulatory compliance data from the combined document text below:\n\n{aggregated_text}")
    
    print("  [PHASE 2] Running QA Verification...")
    verified = call_extraction_ollama(text_model, VERIFIER_PROMPT, f"ORIGINAL TEXT:\n{aggregated_text}\n\nDRAFT JSON:\n{json.dumps(draft)}")
    
    return verified


def generate_agentic_queries(extracted_data, model_name="qwen2.5"):
    material = extracted_data.get("material_base", "packaging")
    contact_type = extracted_data.get("intended_contact_type", "food contact")
    is_colored = extracted_data.get("colorant_compliance_is9833") is not None
    
    print(f"\n [PHASE 4] Generating agentic search queries for material: '{material}'...")

    prompt = f"""You are a search query generator for Indian FSSAI food packaging compliance.
Analyze the following packaging details:
- Material Base: 
{material}
- Intended Contact: 
{contact_type}
- Is Colored: 
{is_colored}

Generate EXACTLY 3 short, highly specific search queries to retrieve legal limits from FSSAI gazettes and BIS standards.
1. Query 1 MUST search for 'specific migration limits' (SML) and 'banned substances' for {material}.
2. Query 2 MUST search for packaging restrictions or bans for '{contact_type}'.
3. Query 3 MUST search for overall migration and heavy metal standards for {material}.

OUTPUT FORMAT:
Return ONLY valid JSON matching this exact structure:
{{
  "queries": [
    "query 1 text",
    "query 2 text",
    "query 3 text"
  ]
}}
"""
    response = ollama.chat(
        model=model_name,
        messages=[{'role': 'system', 'content': prompt}],
        format='json',
        options={'temperature': 0}
    )
    
    queries = []
    try:
        parsed = json.loads(response['message']['content'])
        if isinstance(parsed, dict):
            queries = parsed.get("queries", [])
            if not queries:
                for val in parsed.values():
                    if isinstance(val, list):
                        queries = val
                        break
        elif isinstance(parsed, list):
            queries = parsed
        elif isinstance(parsed, str):
            queries = [parsed]
    except Exception:
        pass

    clean_queries = [q.strip() for q in queries if isinstance(q, str) and len(q.strip()) > 2]
    if not clean_queries:
        clean_queries = [
            f"FSSAI specific migration limits banned substances {material}",
            f"FSSAI packaging regulations {contact_type}",
            f"IS standard food contact {material}"
        ]
    return clean_queries

def retrieve_local_law(queries, top_k=2):
    local_context = "LOCAL DATABASE (FOUNDATIONAL LAWS):\n"
    retrieved_docs = set()
    for query in queries:
        query_embedding = embedding_model.encode([query]).tolist()
        results = collection.query(query_embeddings=query_embedding, n_results=top_k)
        if results['documents'] and len(results['documents']) > 0:
            for doc in results['documents'][0]:
                retrieved_docs.add(doc)
    for doc in retrieved_docs:
        local_context += f"- {doc}\n"
    return local_context

def retrieve_web_law(queries, max_results=2):
    web_context = "WEB SEARCH (DYNAMIC GAZETTES & AMENDMENTS):\n"
    seen_urls = set()
    for query in queries:
        print(f"    Web Search: '{query}'")
        try:
            results = DDGS().text(query, max_results=max_results)
            for result in results:
                url = result.get('href')
                if url in seen_urls: continue
                seen_urls.add(url)
                try:
                    response = requests.get(url, timeout=4)
                    soup = BeautifulSoup(response.text, 'html.parser')
                    paragraphs = soup.find_all('p')
                    page_text = " ".join([p.get_text() for p in paragraphs])
                    web_context += f"Source ({url}):\n{page_text[:800]}\n\n"
                except Exception: continue
        except Exception: continue
    return web_context

def run_hybrid_auditor(extracted_data, model_name="qwen2.5"):
    targeted_queries = generate_agentic_queries(extracted_data, model_name=model_name)
    local_context = retrieve_local_law(targeted_queries)
    web_context = retrieve_web_law(targeted_queries)

    AUDITOR_PROMPT = """You are an expert FSSAI Regulatory Compliance Auditor.
You will be provided with:
1. EXTRACTED SUPPLIER DATA (JSON format)
2. TARGETED LEGAL CONTEXT (Retrieved Local Database & Live Web Gazette Scrapes)

YOUR STRICT AUDITING MANDATES:

1. SPECIFIC MIGRATION LIMITS (SMLs):
   - Check the RETRIEVED LEGAL CONTEXT for specific SML requirements relevant to the extracted 'material_base' (e.g., Antimony for PET).
   - PASS: If an extracted SML value is present and LESS THAN OR EQUAL TO the legal limit in the retrieved context.
   - FAIL: Fail ONLY IF a chemical is explicitly regulated/mandated for this specific polymer AND either:
     (a) its value exceeds the legal threshold, or
     (b) its value is missing/null despite being explicitly required by law for this polymer.
   - DO NOT FAIL ON NULL SMLs: If an SML chemical (e.g., Copper, Iron, Lithium, DEHP, BPA, Cobalt, Barium, Zinc, Manganese) is 'null' in the extracted JSON AND NOT explicitly mandated for this polymer in the retrieved legal context, it is OPTIONAL. DO NOT list it as a failure!

2. OVERALL MIGRATION LIMIT (OML):
   - Legal standard: 60 mg/kg or 10 mg/dm2.
   - Conversion: If unit is mg/dm2, multiply by 6 to convert to mg/kg before comparing.
   - PASS: Calculated mg/kg <= 60 mg/kg.

3. HEAVY METALS & INK / COLORANTS:
   - Heavy metals sum must be <= 100 ppm.
   - Verify IS 15495 (Inks) and IS 9833 (Colorants) compliance declarations.

4. MODERN AMENDMENTS (PFAS & NIAS):
   - Missing (null) PFAS/NIAS declarations are INFORMATIONAL unless explicitly mandated in the legal context. Do not fail for null declarations.

CRITICAL LOGIC CONSISTENCY RULE:
- Your 'Summary of Failures' MUST ONLY include items that were explicitly identified as VIOLATIONS in your legal analysis above.
- NEVER list a parameter in the 'Summary of Failures' if you stated in the body text that it is 'informational' or 'does not fail the audit'.
- If there are zero actual legal violations, 'Summary of Failures' MUST be 'None' and 'Final Verdict' MUST be 'PASS'.

OUTPUT FORMAT:
Provide a highly structured audit report. Begin with 'Final Verdict: PASS' or 'Final Verdict: FAIL', followed by a clear breakdown of the legal reasoning and 'Summary of Failures'.
"""

    user_content = f"EXTRACTED SUPPLIER DATA:\n{json.dumps(extracted_data, indent=2)}\n\n---\n\n{local_context}\n\n{web_context}"
    print("  Analyzing Legal Context and Extracted Data...")
    response = ollama.chat(
        model=model_name,
        messages=[
            {'role': 'system', 'content': AUDITOR_PROMPT},
            {'role': 'user', 'content': user_content}
        ],
        options={'temperature': 0}
    )
    return response['message']['content']

if __name__ == "__main__":
    test_files = [
        "real_test_pdfs/separate_files/Flexible_BOPP_TDS.pdf",
        "real_test_pdfs/separate_files/Flexible_BOPP_CoA.pdf"
    ]
    
    valid_files = [f for f in test_files if os.path.exists(f)]
    
    if not valid_files:
        print(f"Error: None of test files exist: {test_files}")
        exit()

    result = process_supplier_document(valid_files)
    
    if result:
        extracted_params = result.get("extracted_parameters", {})
        
        actual_missing = []
        mandatory_keys = ["overall_migration_limit", "heavy_metals_sum", "ink_compliance_is15495"]

        for key in mandatory_keys:
            val = extracted_params.get(key)
            empty_values = [None, "null", "N/A", "Not explicitly stated", ""]
            if val in empty_values:
                actual_missing.append(key)
            elif isinstance(val, dict):
                if val.get("value") in empty_values: 
                    actual_missing.append(key)
        
        result["missing_parameters_list"] = actual_missing
        
        if len(actual_missing) > 0:
            result["audit_status"] = "INCOMPLETE"
            print("\n [PHASE 3] ALERT: Document is missing mandatory baseline parameters.")
            print(f"Missing fields: {actual_missing}")
            print("Action: Halting pipeline. Triggering request for missing CoA/DoC from supplier.")
            print(json.dumps(result, indent=2))
        else:
            result["audit_status"] = "READY_FOR_AUDIT"
            print("\n [PHASE 3] SUCCESS: All mandatory baselines found.")
            
            final_report = run_hybrid_auditor(result)
            
            print("\n==========================================")
            print("   FINAL FSSAI COMPLIANCE AUDIT REPORT    ")
            print("==========================================")
            print(final_report)