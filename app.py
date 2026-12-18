import streamlit as st
import pandas as pd
import os
import tempfile
import re
import base64
from io import BytesIO
from xhtml2pdf import pisa
import requests

from RAG_Auditor_Master_Pipeline import process_supplier_document, run_hybrid_auditor

def extract_verdict(report_text):
    """Pulls the final PASS/FAIL string from the Agentic RAG report."""
    match = re.search(r'Final Verdict:\s*(PASS|FAIL|CONDITIONAL)', report_text, re.IGNORECASE)
    return match.group(1).upper() if match else "UNKNOWN"

def generate_single_pdf(doc_name, report_text):
    """Generates a styled PDF for a single document's audit report."""
    html_content = f"""
    <html>
    <head>
        <style>
            body {{ font-family: Helvetica, Arial, sans-serif; font-size: 12px; color: #333; line-height: 1.6; }}
            h2 {{ color: #1e293b; text-align: center; border-bottom: 2px solid #cbd5e1; padding-bottom: 10px; }}
            .report-content {{ background-color: #f8fafc; border-left: 4px solid #94a3b8; padding: 15px; margin-top: 20px; }}
        </style>
    </head>
    <body>
        <h2>FSSAI Agentic Audit Report</h2>
        <p><b>Target Document(s):</b> {doc_name}</p>
        <div class="report-content">
            {report_text.replace(chr(10), '<br>')}
        </div>
    </body>
    </html>
    """
    pdf_buffer = BytesIO()
    pisa.CreatePDF(BytesIO(html_content.encode("utf-8")), dest=pdf_buffer)
    return pdf_buffer.getvalue()

def create_download_link(pdf_bytes, filename):
    """Encodes PDF bytes into a clickable Base64 HTML download link."""
    b64 = base64.b64encode(pdf_bytes).decode()
    return f'<a href="data:application/pdf;base64,{b64}" download="{filename}" style="color: #2563eb; font-weight: bold; text-decoration: none;">Download PDF</a>'

st.set_page_config(page_title="FSSAI AI Auditor", layout="wide")
st.title("FSSAI Compliance Analyzer")
st.markdown("Upload supplier TDS/CoA PDFs (text or scanned images) to run the Multi-Agent Extraction and Legal Audit.")

if "processed_data" not in st.session_state:
    st.session_state.processed_data = None

uploaded_files = st.file_uploader(
    "Upload Supplier Documents", 
    type=["pdf"], 
    accept_multiple_files=True 
)

combine_files = st.checkbox(
    "Combine uploaded files into 1 Audit Packet (e.g. TDS + CoA for same SKU)", 
    value=True,
    help="Check this if your uploaded files represent a single item (e.g. 1 TDS file + 1 CoA file)."
)

if st.button("Run Audit", key="run_audit_btn") and uploaded_files:
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    master_report_data = []

    if combine_files:
        batches = [uploaded_files] 
    else:
        batches = [[f] for f in uploaded_files] 

    for idx, batch in enumerate(batches):
        batch_names = " + ".join([f.name for f in batch])
        status_text.text(f"Auditing Intake ({idx+1}/{len(batches)}): {batch_names}")
        
        tmp_paths = []
        try:
            for file in batch:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(file.getvalue())
                    tmp_paths.append(tmp.name)

            result = process_supplier_document(tmp_paths)
            extracted_params = result.get("extracted_parameters", {}) if result else {}
            material = extracted_params.get("material_base", "Unknown")
            
            mandatory_keys = ["overall_migration_limit", "heavy_metals_sum", "ink_compliance_is15495"]
            actual_missing = []
            
            for key in mandatory_keys:
                val = extracted_params.get(key)
                empty_values = [None, "null", "N/A", "Not explicitly stated", ""]
                if val in empty_values or (isinstance(val, dict) and val.get("value") in empty_values): 
                    actual_missing.append(key)
            
            if actual_missing:
                missing_str = ", ".join(actual_missing)
                error_report = f"Pipeline Halted at Phase 3 (Universal Gatekeeper).\n\nThe intake failed to proceed to Phase 4 because it is missing mandatory baseline tests across all uploaded files: {missing_str}."
                pdf_bytes = generate_single_pdf(batch_names, error_report)
                download_link = create_download_link(pdf_bytes, f"Audit_Report_{batch_names}.pdf")
                
                master_report_data.append({
                    "Document Name": batch_names,
                    "Material": material,
                    "Intake Status": "INCOMPLETE",
                    "Final Verdict": "FAIL (MISSING DATA)",
                    "Missing Baselines": missing_str,
                    "Full Report": download_link
                })
            else:
                report = run_hybrid_auditor(result)
                verdict = extract_verdict(report)
                
                pdf_bytes = generate_single_pdf(batch_names, report.strip())
                download_link = create_download_link(pdf_bytes, f"Audit_Report_{batch_names}.pdf")
                
                master_report_data.append({
                    "Document Name": batch_names,
                    "Material": material,
                    "Intake Status": "READY_FOR_AUDIT",
                    "Final Verdict": verdict,
                    "Missing Baselines": "None",
                    "Full Report": download_link
                })
                
        except Exception as e:
             master_report_data.append({
                    "Document Name": batch_names,
                    "Material": "ERROR",
                    "Intake Status": "ERROR",
                    "Final Verdict": "ERROR",
                    "Missing Baselines": "ERROR",
                    "Full Report": str(e)
                })
        finally:
            for p in tmp_paths:
                if os.path.exists(p):
                    os.remove(p)
            
        progress_bar.progress((idx + 1) / len(batches))
        
    status_text.success(f"Successfully processed intake!")
    st.session_state.processed_data = master_report_data


if st.session_state.processed_data:
    df = pd.DataFrame(st.session_state.processed_data)
    st.markdown("### Master Audit Report Summary")

    def color_verdict(val):
        if 'PASS' in str(val):
            return '<span style="color: #166534; font-weight: bold;">PASS</span>'
        elif 'FAIL' in str(val):
            return '<span style="color: #991b1b; font-weight: bold;">FAIL</span>'
        elif 'ERROR' in str(val):
            return '<span style="color: #ea580c; font-weight: bold;">ERROR</span>'
        return val

    df['Final Verdict'] = df['Final Verdict'].apply(color_verdict)
    
    raw_html_table = df.to_html(escape=False, index=False, classes="styled-table")
    
    css = """
    <style>
        .styled-table { width: 100%; border-collapse: collapse; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; font-size: 14px; margin-bottom: 30px; }
        .styled-table th, .styled-table td { border: 1px solid #e2e8f0; padding: 12px; text-align: left; vertical-align: middle; }
        .styled-table th { background-color: #f8fafc; color: #475569; font-weight: 600; text-transform: uppercase; font-size: 12px; letter-spacing: 0.5px; }
        .styled-table tr:nth-child(even) { background-color: #fcfcfc; }
        .styled-table tr:hover { background-color: #f1f5f9; }
    </style>
    """
    
    st.iframe(src="data:text/html;charset=utf-8," + requests.utils.quote(css + raw_html_table), height=400)
    
    st.divider()

    if st.button("Clear Dashboard", key="clear_dashboard_btn"):
        st.session_state.processed_data = None
        st.rerun()