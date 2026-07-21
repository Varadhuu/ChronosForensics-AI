import os
import zipfile
import xml.etree.ElementTree as ET

def docx_to_text(docx_path, output_txt_path):
    print(f"Extracting text from DOCX: {docx_path}...")
    try:
        with zipfile.ZipFile(docx_path) as docx:
            xml_content = docx.read('word/document.xml')
            root = ET.fromstring(xml_content)
            
            # OpenXML word processing namespace
            namespace = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
            paragraphs = []
            for para in root.iter(namespace + 'p'):
                texts = [node.text for node in para.iter(namespace + 't') if node.text]
                if texts:
                    paragraphs.append("".join(texts))
            
            full_text = "\n\n".join(paragraphs)
            with open(output_txt_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
            print(f"Successfully wrote {len(full_text)} characters to {output_txt_path}")
            return True
    except Exception as e:
        print(f"Error parsing DOCX {docx_path}: {e}")
        return False

def pdf_to_text(pdf_path, output_txt_path):
    print(f"Attempting to extract text from PDF: {pdf_path}...")
    try:
        import pypdf
        reader = pypdf.PdfReader(pdf_path)
        text_parts = []
        for i, page in enumerate(reader.pages):
            t = page.extract_text()
            if t:
                text_parts.append(f"--- PAGE {i+1} ---\n" + t)
        full_text = "\n\n".join(text_parts)
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write(full_text)
        print(f"Successfully wrote {len(full_text)} characters to {output_txt_path}")
        return True
    except ImportError:
        print("pypdf is not installed. Attempting to install pypdf...")
        import subprocess
        try:
            subprocess.run(["pip", "install", "pypdf"], check=True)
            import pypdf
            reader = pypdf.PdfReader(pdf_path)
            text_parts = []
            for i, page in enumerate(reader.pages):
                t = page.extract_text()
                if t:
                    text_parts.append(f"--- PAGE {i+1} ---\n" + t)
            full_text = "\n\n".join(text_parts)
            with open(output_txt_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
            print(f"Successfully wrote {len(full_text)} characters to {output_txt_path}")
            return True
        except Exception as ex:
            print(f"Failed to install pypdf or parse PDF: {ex}")
            return False
    except Exception as e:
        print(f"Error parsing PDF {pdf_path}: {e}")
        return False

if __name__ == "__main__":
    # Extract report.docx
    docx_path = "report.docx"
    docx_out = "report_text.txt"
    docx_to_text(docx_path, docx_out)
    
    # Extract ForensiAI-X_IEEE_Paper-1.pdf
    pdf_path = "ForensiAI-X_IEEE_Paper-1.pdf"
    pdf_out = "friend_paper_text.txt"
    pdf_to_text(pdf_path, pdf_out)
