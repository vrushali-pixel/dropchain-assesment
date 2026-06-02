import { useState } from 'react'

interface Citation {
  text: string;
  metadata: { start: number; end: number; }
}

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState('');
  const [isIngested, setIsIngested] = useState(false);
  
  const [query, setQuery] = useState('');
  const [isQuerying, setIsQuerying] = useState(false);
  const [answer, setAnswer] = useState('');
  const [citations, setCitations] = useState<Citation[]>([]);

  const API_URL = 'http://localhost:8000';

  const handleUpload = async () => {
    if (!file) return;
    setIsUploading(true);
    setUploadMessage('');
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${API_URL}/ingest`, { method: 'POST', body: formData });
      const data = await res.json();
      if (res.ok) {
        setUploadMessage(data.message);
        setIsIngested(true);
      } else {
        setUploadMessage(data.detail || 'Upload failed');
      }
    } catch {
      setUploadMessage('Connection error. Please confirm the backend Docker system is live.');
    }
    setIsUploading(false);
  };

  const handleQuery = async () => {
    if (!query.trim()) return;
    setIsQuerying(true);
    setAnswer('');
    setCitations([]);

    try {
      const res = await fetch(`${API_URL}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: query }),
      });
      const data = await res.json();
      if (res.ok) {
        setAnswer(data.answer);
        setCitations(data.citations);
      } else {
        setAnswer(data.detail || 'Error generating contextual retrieval.');
      }
    } catch {
      setAnswer('Network link error. Failed to reach verification agent.');
    }
    setIsQuerying(false);
  };

  return (
    <div className="app-grid">
      <div className="sidebar">
        <div>
          <h2 style={{fontSize: '1.1rem', margin: '0 0 1.5rem 0', color: '#0f172a'}}>Knowledge Base</h2>
          <div className="card" style={{padding: '1rem'}}>
            <h3 style={{fontSize: '0.88rem', color: '#64748b'}}>Ingest Reference Data</h3>
            <div style={{marginBottom: '1rem'}}>
              <input 
                type="file" 
                accept=".txt" 
                style={{fontSize: '0.85rem', width: '100%'}}
                onChange={(e) => setFile(e.target.files?.[0] || null)} 
              />
            </div>
            <button 
              className="btn" 
              onClick={handleUpload} 
              disabled={!file || isUploading}
            >
              {isUploading ? 'Ingesting chunks...' : 'Run Ingestion'}
            </button>
          </div>
        </div>

        {uploadMessage && (
          <div className={`status-banner ${isIngested ? 'success' : 'info'}`} style={{marginTop: 'auto'}}>
            <strong>System Log:</strong>
            <p style={{margin: '0.25rem 0 0 0', fontSize: '0.85rem'}}>{uploadMessage}</p>
          </div>
        )}
      </div>

      <div className="workspace">
        <div className="header">
          <h1>Drop Chain Contextual Workspace</h1>
          <span className={`badge ${isIngested ? 'active' : ''}`}>
            {isIngested ? '● Document Active' : '○ Standby Mode'}
          </span>
        </div>

        <div className="content-area">
          <div style={{display: 'flex', flexDirection: 'column', gap: '1.5rem'}}>
            <div className="chat-input-box">
              <input 
                type="text" 
                placeholder="Ask an agent an analysis question about your document..." 
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleQuery()}
              />
              <button 
                className="btn" 
                style={{width: 'auto', padding: '0.5rem 1.5rem'}}
                onClick={handleQuery} 
                disabled={!query || isQuerying}
              >
                {isQuerying ? 'Analyzing...' : 'Query'}
              </button>
            </div>

            {answer && (
              <div className="card" style={{borderColor: '#bbf7d0'}}>
                <h3 style={{color: '#166534', fontWeight: 700}}>Context-Isolated Response</h3>
                <p style={{lineHeight: 1.6, fontSize: '0.98rem', margin: 0, color: '#0f172a', whiteSpace: 'pre-line'}}>{answer}</p>
              </div>
            )}
          </div>

          <div className="card" style={{height: 'fit-content', maxHeight: '80vh', overflowY: 'auto'}}>
            <h3>Source Citations</h3>
            {citations.length === 0 ? (
              <p style={{color: '#94a3b8', fontSize: '0.9rem', margin: 0}}>No references loaded yet. Submit a query to review context verification snippets.</p>
            ) : (
              citations.map((c, i) => (
                <div key={i} className="citation-node">
                  <div style={{fontWeight: 600, color: '#475569', fontSize: '0.75rem', marginBottom: '0.25rem'}}>
                    CHUNK DETECTED (Character Offsets: {c.metadata.start} - {c.metadata.end})
                  </div>
                  <div>"{c.text}"</div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
export default App
