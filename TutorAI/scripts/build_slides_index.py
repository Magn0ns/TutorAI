import os, json, hashlib, pathlib
from typing import Dict, Any, List
 
RAW_DIR = pathlib.Path("data/raw")
INDEX_DIR = pathlib.Path("data/index")
MANIFEST_PATH = INDEX_DIR / "manifest.json"
 
SUPPORTED = {".pdf"}  # puoi aggiungere altro se vuoi
 
def sha256_file(path: pathlib.Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
 
def load_manifest() -> Dict[str, Any]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"files": {}}  # key: relative path, value: metadata
 
def save_manifest(manifest: Dict[str, Any]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)
 
def extract_pdf_to_json(pdf_path: pathlib.Path, out_json: pathlib.Path) -> None:
    # Loader stile “prof”: PyPDFLoader (LangChain)
    from langchain_community.document_loaders import PyPDFLoader
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()  # un Document per pagina
 
    slides: List[Dict[str, Any]] = []
    for i, d in enumerate(docs, start=1):
        text = (d.page_content or "").strip()
        if not text:
            continue
        slides.append({
            "source": str(pdf_path.relative_to(RAW_DIR)),
            "page": i,
            "content": text
        })
 
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(slides, ensure_ascii=False, indent=2), encoding="utf-8")
 
def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    known_files = manifest["files"]
 
    # Scansiona RAW_DIR
    current_paths = []
    for p in RAW_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            rel = str(p.relative_to(RAW_DIR))
            current_paths.append(rel)
 
            file_hash = sha256_file(p)
            entry = known_files.get(rel)
 
            # Decide se rigenerare
            if entry and entry.get("sha256") == file_hash and pathlib.Path(entry["index_json"]).exists():
                # file già indicizzato e immutato
                continue
 
            # genera/rigenera
            out_json = INDEX_DIR / (p.stem + ".extracted.json")
            extract_pdf_to_json(p, out_json)
 
            known_files[rel] = {
                "sha256": file_hash,
                "index_json": str(out_json),
            }
 
    # Rimuovi dal manifest file che non esistono più
    removed = [rel for rel in list(known_files.keys()) if rel not in current_paths]
    for rel in removed:
        # opzionale: cancella anche il json associato
        idx = known_files[rel].get("index_json")
        if idx and pathlib.Path(idx).exists():
            pathlib.Path(idx).unlink(missing_ok=True)
        del known_files[rel]
 
    save_manifest(manifest)
    print(f"Indicizzazione completata. Totale file tracciati: {len(known_files)}. Rimossi: {len(removed)}.")
 
if __name__ == "__main__":
    main()