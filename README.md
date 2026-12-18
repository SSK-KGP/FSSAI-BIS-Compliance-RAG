# FSSAI & BIS Packaging Compliance Auditor

Checking food-contact packaging compliance by hand gets messy fast. A supplier sends a digital spec sheet in one PDF, a scanned lab certificate in another, and I end up cross-checking migration numbers, heavy metals, and ink declarations against FSSAI rules and BIS standards. I built this tool to automate that audit locally using Ollama, ChromaDB, and Streamlit-no supplier PDFs ever leave your machine. My schema drafts and working notes live in [Compliance Analysis](https://notebook.google.com/notebook/177d624b-dfea-4dc3-8e27-3ee12598fb82).

## How it works

I kept two jobs separate in the pipeline: LLMs handle reading messy documents and weighing legal context, while plain Python handles the pass/fail gatekeeping.

```text
Supplier PDFs (single packet or separate TDS + CoA files)
        │
        ▼
1. Intake & Extraction
   - Page has >= 30 chars of text -> PyMuPDF
   - Page has < 30 chars (scan)   -> Render PNG -> LLaVA (vision)
   - Combined text -> Few-shot LLM (strict JSON, temperature=0)
        │
        ▼
2. QA Check (Maker-Checker)
   - Second LLM pass compares draft JSON against raw source text
        │
        ▼
3. Gatekeeper (plain Python)
   - Checks overall_migration_limit, heavy_metals_sum, ink_compliance_is15495
   - Missing or null -> STOP (INCOMPLETE) + export missing-data PDF
   - All present     -> continue to Step 4
        │
        ▼
4. Hybrid Legal Auditor
   - Local ChromaDB (fssai_regulations) + live web search (ddgs + BeautifulSoup)
   - Unit conversions + polymer-specific SML checks -> PASS / FAIL PDF report

```

A key design call I made was keeping Step 3 strictly **universal**. Every printed plastic package needs OML, heavy metals, and ink compliance, so Python safely blocks those upfront. Polymer-specific SMLs (Antimony for PET, BPA for Polycarbonate, DEHP for PVC) wait until Step 4-otherwise the pipeline would constantly reject completely safe materials that don't use those chemicals.

I also kept the extraction step literal: it pulls numbers and units as written without converting or summarizing, leaving any math for Step 4.

## Stack

* **PDFs & scans:** 'PyMuPDF' ('pymupdf' / 'fitz') for native text and rasterizing scanned pages ('dpi=150'), falling back to 'LLaVA' via Ollama so lab tables stay intact visually.
* **Local LLMs:** Ollama models at 'temperature=0' with 'format='json''. I tested 'llama3.1' (8B), 'qwen2.5' (7B/14B), and 'mistral-nemo' (12B).
* **Vector search:** 'all-MiniLM-L6-v2' embeddings with local 'ChromaDB' ('./chroma_db', collection 'fssai_regulations'). I considered PostgreSQL/pgvector early on before going local-first.
* **Live amendments:** 'ddgs' + 'requests' + 'BeautifulSoup' to catch recent regulatory updates that aren't in the static PDFs.
* **UI & exports:** 'Streamlit', 'pandas', and 'xhtml2pdf' for multi-file packet uploads and Base64 PDF downloads straight from the summary table.

## Standards & extraction fields

The base rules I pull from are **FSSAI (Packaging) Regulations, 2018** along with later updates (2022 migration/water and DEHP limits; 2025 PFAS/BPA and recycled plastic rules; 2026 NIAS, MAP/aseptic packaging, and the August 10, 2026 pan masala ban on plastics, foil, and metallised layers), the **2025 rPET Guidelines** ('FCM-PET-X' labeling), **BIS IS 9845** (migration simulants: distilled water, 3% acetic acid, 10%/50% ethanol, n-heptane), and **BIS IS 15495:2020** (printing inks, Arsenic capped at 25 ppm).

My starting schema captured polymer base, intended contact category, thermal limits, OML (<= 60 mg/kg or <= 10 mg/dm² per IS 9845), heavy metals sum (<= 100 ppm for Pb, Cd, Hg, Cr VI) plus individual values, SMLs for Ba, Co, and Sb, and IS 15495 ink compliance. Comparing that schema against the actual gazettes surfaced a batch of gaps I added afterward:

* **Extra SMLs (Table 1 & 2022 amendment):** 'copper_cu' (5.0 mg/kg), 'iron_fe' (48.0), 'lithium_li' (0.6), 'manganese_mn' (0.6), 'zinc_zn' (25.0), 'dehp' (1.5), and 'bpa_bisphenol_a'-alongside existing limits like Antimony in PET (0.04 mg/kg), Barium (1.0), and Cobalt (0.05).
* **Ink Arsenic:** 'arsenic_as_ppm' (<= 25 ppm under IS 15495:2020).
* **Migration test conditions:** 'test_conditions.simulant_used' and 'temperature_time', because a film that passes in water can still fail in n-heptane for fatty foods.
* **Colorants:** 'colorant_compliance_is9833' and 'visible_colour_migration_detected' (no naked-eye bleed into the simulant).
* **Recycled content & 2025/2026 declarations:** 'is_recycled', 'recycled_content_percentage', 'pfas_free_declaration', 'nias_compliance_declaration', and 'advanced_packaging_type'.

I also strip Unicode symbols ('°', '\u00b0', '%') from units during extraction ('"C"' instead of '"°C"') so JSON parsing and PDF generation don't choke on them.

**Not yet in ChromaDB:** **IS 9833** (permitted colorants), the Schedule III polymer standards (**IS 12252** for PET, **IS 10910** for PP, **IS 10146** for PE), and **IS 14534:2023** (calculating recycled content). Right now those fall back to live web search.

## What I ran into (and how I fixed it)

### Don't let small LLMs keep score

Llama 3.1 8B extracted 'null' values accurately, then casually returned 'missing_parameters_list: []' and marked incomplete docs as 'READY_FOR_AUDIT'. So I made Python ignore the model's 'audit_status' and 'missing_parameters_list' and check 'extracted_parameters' directly.

### '0' is a valid lab result

Early on, I had '0' and '"0"' in my 'empty_values' list, which broke compliant lab reports showing "Not Detected" ('0 ppm'). I pulled them out so only '[None, "null", "N/A", "Not explicitly stated", ""]' count as missing, and leaned on negative constraints in the prompt to stop the model from inventing zeros.

### Literal extraction traps on TDS docs

On the Cosmo Films TDS ('191623525062.pdf'), the 8B model pulled **90 °C** (the printer head's initial activation temp) instead of temp resistance (60 °C) / hot water resistance (78 °C), and flattened *"Ready made food labels"* / *"Fruits & Meat label"* into generic *"Food Contact"*. Adding few-shot examples, telling it to ignore activation temps and stop summarizing, tightening my QA verifier prompt, and switching to 'qwen2.5' fixed most of that.

### The 'mg/dm²' vs. 'mg/kg' mismatch

FSSAI SML tables are only published in 'mg/kg', OML allows either ('60 mg/kg' or '10 mg/dm²'), and suppliers frequently report lab results in 'mg/dm²'. Instead of asking the extractor to do math, I convert 'mg/dm²' to 'mg/kg' in Step 4 using the standard factor of 6 ('mg_per_dm2 * 6').

### Vector blindspots and rule bleed

With 'top_k=3', ChromaDB missed BPA rules on a Polycarbonate test payload and passed it anyway. On the flip side, broad DuckDuckGo scrapes returned the full SML table, so the auditor tried enforcing PVC/Polycarbonate chemicals (DEHP, BPA) on PET. I updated the prompt to enforce SMLs only when tied directly to the extracted 'material_base'. Long term, a JSON rule lookup (see below) is cleaner than stuffing exceptions into prompts.

### False positives and LLM self-contradictions

Testing a split PET packet ('PET_Film_TDS.pdf' + 'PET_Film_CoA.pdf') caught two subtle prompt bugs back to back. On Run 1, every chemical test passed, yet the auditor failed the packet because voluntary 'pfas_free_declaration' and 'nias_compliance_declaration' fields were 'null'. After I relaxed that rule on Run 2, the model explained in the body text that 8 unlisted SMLs (Co, Cu, Fe, Li, Mn, Zn, DEHP, BPA) were informational and didn't fail the audit-then immediately listed all 8 under **Summary of Failures** and issued a **FAIL**. Adding explicit *don't fail on optional nulls* wording plus a consistency rule (the summary can only list real violations from the analysis above; otherwise 'None' and 'PASS') fixed it cleanly.

### Split supplier files ('TDS' + 'CoA')

Suppliers usually send polymer/ink specs and lab reports as separate PDFs. Initially 'app.py' looped over uploads one at a time, so both halves failed Step 3. I updated 'process_supplier_document()' to take a list of file paths and merge page-level output into one intake block, toggled in Streamlit via **"Combine uploaded files into 1 Audit Packet"**.

### Package & Streamlit quirks

* 'duckduckgo-search' was renamed to 'ddgs' ('pip uninstall duckduckgo-search && pip install ddgs'), which fixed the runtime warnings and empty scrapes I was hitting.
* ChromaDB throws 'NotFoundError: Collection [fssai_regulations] does not exist' until 'build_chroma_db.py' runs once, so I switched to 'get_or_create_collection'.
* Clicking a download button used to wipe the Streamlit screen, so I moved results into 'st.session_state.processed_data', added unique 'key=' values on buttons to stop 'StreamlitDuplicateElementId', and made Step 3 halts export an "Incomplete Data" PDF instead of leaving dead text in the table.
* 'st.components.v1.html' is slated for removal after June 1, 2026; replacing it with either 'st.html(css + raw_html_table)' or 'st.iframe(src="data:text/html;charset=utf-8," + requests.utils.quote(css + raw_html_table), height=400)' clears the warning (just skip 'scrolling=True' on 'st.iframe', since it throws 'TypeError' in this Streamlit version-handle vertical overflow in CSS with 'overflow-y: auto; max-height: 400px; display: block;' instead).



## Test runs

| Document(s) | Case | Extracted highlights | Outcome |
| --- | --- | --- | --- |
| 'Untitled_Document.pdf' | Full single PDF | 10 SMLs (Ba 0.1, Co 0.01, Cu 0.1, Fe 1.0, Li 0.05, Mn 0.05, Zn 1.0, Sb 0.02, DEHP 0.0, BPA 0.0 mg/kg), OML 4.2 mg/dm² (25.2 mg/kg), HM 15 ppm, IS 15495 & IS 9833, PFAS/NIAS 'true' | **PASS** - no violations |
|  '191623525062.pdf' | Incomplete TDS (no CoA) | Missing 'overall_migration_limit', 'heavy_metals_sum', 'ink_compliance_is15495' | **HALTED (Phase 3)** - blocked before Step 4  |
|  'PET_Film_TDS.pdf' + 'PET_Film_CoA.pdf' (Run 1) | Split packet, pre-fix | OML 4.2 mg/dm² (25.2 mg/kg), HM 4 ppm, Sb 0.02 mg/kg, IS 15495; PFAS/NIAS 'null' | **FAIL (false positive)** - tripped on missing PFAS/NIAS  |
|  'PET_Film_TDS.pdf' + 'PET_Film_CoA.pdf' (Run 2) | Split packet, Rule 4 relaxed | Same values; 8 optional SMLs marked informational in body | **FAIL (contradiction)** - summary listed those 8 as failures  |
|  'PET_Film_TDS.pdf' + 'PET_Film_CoA.pdf' (Runs 3 & 4) | Split packet, consistency rule | OML 4.2 mg/dm² (25.2 mg/kg), HM 4 ppm, Sb 0.02 (<= 0.04), Ba 0.1 (<= 1.0), IS 15495; optional nulls skipped | **PASS** - 'Summary of Failures: None'  |
| 'Doc_1_Text_TDS.pdf' + 'Doc_2_Scanned_Image_CoA.pdf' | Mixed digital TDS + scan CoA | Doc 1: 569 chars native text (BOPP, 120 °C, IS 15495); Doc 2: 0 chars (scan: OML 3.8 mg/dm², HM 5 ppm, Ba 0.1, Co 0.01 mg/kg) | **Fixture verified** - splits cleanly to PyMuPDF + LLaVA (audit PDF not recorded yet)  |

Because routing checks 'len(text) < 30' page by page, all four combinations work with no code changes: text + text (~1–2 s), text + scan, scan + text, and scan + scan (~10–15 s per scanned page).

## Running it locally

Install the dependencies:

```bash

pip install streamlit pandas openpyxl pymupdf ollama chromadb sentence-transformers requests beautifulsoup4 ddgs xhtml2pdf reportlab pillow

```

Pull the local models:

```bash

ollama pull qwen2.5   # extraction & audit (llama3.1 / mistral-nemo also work)
ollama pull llava     # vision fallback for scanned pages

```

Drop your FSSAI and BIS PDFs into 'build_chroma_db.py', update the file paths, and run it once to populate './chroma_db':

```bash

python build_chroma_db.py

```

Make sure 'app.py' points to the backend module ('RAG_Auditor_Master_Pipeline.py', originally 'fssai_pipeline.py'), then launch the UI:

```bash

streamlit run app.py

```

I generate synthetic test pairs under 'test_web_search_documents/' (via 'generate_web_test_files.py') and 'test_separate_documents/'.

## What's next

* **Rule matrix ('fssai_rules.json'):** I want to replace prompt-level polymer exceptions with a deterministic JSON/YAML lookup run before Step 4 so only the 2–3 rules matching the exact material and food contact type enter the prompt. That scales past 100+ exceptions without bloating context.
* **Throughput:** Local Ollama processes PDFs sequentially so I don't blow out VRAM. To scale up, I'll swap in a cloud LLM API and run batches via 'concurrent.futures'.
* **Missing BIS docs:** Ingest IS 9833, Schedule III polymer standards (IS 12252, IS 10910, IS 10146), and IS 14534:2023 into ChromaDB.
* **Document triage & overrides:** Tag uploads as 'spec_sheet', 'compliance_certificate', or 'non_relevant_ignore', and weight supplier-provided batch certificates above generic gazette chunks during retrieval.
* **Human review & API:** Expose the editable Step 2 JSON in Streamlit with a verify/approve step before auditing, and wrap the pipeline in FastAPI for ERP integration.
